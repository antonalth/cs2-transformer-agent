#!/bin/bash
# Called by ./arena. The game, managed SDK and credentials stay outside the source tree.
set -euo pipefail
game="$ROOT/server/game"
source_root="$(dirname "$ROOT")"
image=sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880
docker ps --format '{{.Names}} {{.Status}}'
run=(--user 1000:1000 --cap-drop ALL --security-opt no-new-privileges --ulimit core=0 --init --rm)
case "$1" in
stage-server)
    test ! -e "$game" || { echo "Server already staged" >&2; exit 1; }
    (cd "$STATE/packages"; sha256sum -c "$OLDPWD/packages.sha256")
    mkdir -p "$ROOT/server" "$STATE/sdk"
    cp -R --reflink=always "$source_root/install/game" "$game"
    docker run "${run[@]}" --network none -v "$game:/game" -v "$STATE/packages:/packages:ro" \
        -v "$STATE/sdk:/sdk" -w /game/csgo --entrypoint timeout "$image" 120 bash -ec '
        tar xzf /packages/mm.tgz
        for z in css bcapi bcmm; do unzip -oq "/packages/$z.zip"; done
        sed -i "/Game_LowViolence.*csgo_lv/i Game csgo/addons/metamod" gameinfo.gi
        sed -i "s/require_permissions\x22: false/require_permissions\x22: true/" addons/BotController/config.json
        cd addons/counterstrikesharp/configs
        sed "s/AutoUpdateEnabled\x22: true/AutoUpdateEnabled\x22: false/" core.example.json >core.json
        tar xzf /packages/dotnet.tgz -C /sdk'
    ;;
build-server)
    mkdir -p "$STATE/build"
    docker run "${run[@]}" --network none -v "$STATE/sdk:/sdk:ro" -v "$PWD:/src:ro" \
        -v "$game/csgo/addons/counterstrikesharp:/css:ro" -v "$STATE/build:/dest" \
        -e HOME=/tmp -e DOTNET_CLI_TELEMETRY_OPTOUT=1 -e DOTNET_NOLOGO=1 \
        -w /tmp --entrypoint timeout "$image" 60 bash -ec '
        mkdir src; cd src; cp /src/Arena*.cs /src/Arena.csproj .
        /sdk/dotnet build -o /tmp/build -v:q
        cp /tmp/build/Arena.dll /dest/Arena.new
        mv /dest/Arena.new /dest/Arena.dll'
    ;;
server)
    if [[ -z ${PLAY:-} && ${LAN:-0} == 0 ]]; then PLAY=1; fi
    test -s "$STATE/build/Arena.dll"
    test -s "$game/csgo/gameinfo.gi"
    grep -q '"require_permissions": true' "$game/csgo/addons/BotController/config.json"
    grep -q '"AutoUpdateEnabled": false' "$game/csgo/addons/counterstrikesharp/configs/core.json"
    mkdir -p "$STATE/bridge"
    camera=$(docker inspect -f '{{.NetworkSettings.Networks.arena_default.IPAddress}}' arena-steam-1)
    [[ $camera =~ ^[0-9.]+$ ]]
    publish=()
    extra=()
    if [[ ${PLAY:-0} == 1 ]]; then
        [[ ${LAN:-0} == 0 ]]
        docker exec -e RECORD="${RECORD:-0}" arena-steam-1 timeout 5 bash -ec '
            mkdir -p /frames/seat; chmod 2770 /frames/seat
            echo "$RECORD" > /frames/seat/record'
        extra=(--group-add 2001 -e ARENA_PLAYER=1 -e ARENA_PROBE="${PROBE:-}" -e ARENA_MOTION="${ARENA_MOTION:-0}"
            -v "$STATE/frames/seat:/seat")
    fi
    if [[ ${LAN:-0} == 1 ]]; then publish=(-p "$IP:27015:27015/udp"); fi
    cd "$STATE"
    test -s game-password.txt || openssl rand -hex 16 >game-password.txt
    {
        printf 'sv_password "%s"\n' "$(<game-password.txt)"
        printf '%s\n' 'sv_lan 1' 'sv_hibernate_when_empty 1' 'hostname "Arena - Dust II"' \
            'bot_quota_mode normal' 'bot_join_after_player 0' 'bot_difficulty 3' \
            'mp_match_end_restart 1' 'mp_match_end_changelevel 0' 'mp_force_pick_time 5' \
            'mp_autokick 0' \
            'mp_teammates_are_enemies 1' 'mp_forcecamera 0' 'mp_allowspectators 1' 'mp_autoteambalance 0'
        if [[ ${PLAY:-0} == 1 ]]; then
            printf '%s\n' 'bot_quota_mode fill' 'bot_quota 24' 'mp_limitteams 0' 'mp_dm_teammode 0' 'mp_randomspawn 1' \
                'mp_respawn_immunitytime 0' 'mp_use_respawn_waves 0' 'mp_freezetime 0' \
                'mp_dm_time_between_bonus_min 9999' 'mp_dm_time_between_bonus_max 9999' \
                'mp_warmuptime 5' 'spec_freeze_time 0' 'spec_freeze_traveltime 0' 'mp_deathcam_skippable 1'
        else
            echo 'bot_quota 8'
        fi
    } >arena.cfg
    docker run -dt "${run[@]}" --name arena-server --network arena_default "${publish[@]}" "${extra[@]}" \
        -v "$game:/game" -v "$STATE/bridge:/bridge" -v "$STATE/arena.cfg:/game/csgo/cfg/arena.cfg:ro" \
        -v "$STATE/arena.cfg:/game/csgo/cfg/gamemode_deathmatch_server.cfg:ro" \
        -v "$STATE/build/Arena.dll:/game/csgo/addons/counterstrikesharp/plugins/Arena/Arena.dll:ro" \
        -v "$source_root/home/.local/share/Steam/steamcmd/linux64:/tmp/home/.steam/sdk64:ro" \
        -w /game -e ARENA_CAMERA="$camera" -e HOME=/tmp/home --entrypoint /game/cs2.sh "$image" \
        -dedicated -insecure -maxplayers_override 24 -port 27015 +sv_lan 1 +game_type 1 +game_mode 2 +map de_dust2 +exec arena.cfg
    address=$(docker inspect -f '{{.NetworkSettings.Networks.arena_default.IPAddress}}' arena-server)
    [[ $address =~ ^[0-9.]+$ ]]
    printf 'spec_show_xray 0\npassword "%s"\nconnect %s:27015\n' "$(<game-password.txt)" "$address" |
        docker exec -e PLAY="${PLAY:-0}" -i arena-steam-1 timeout 5 bash -ec '
        umask 077
        cd "$HOME/.local/share/Steam/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg"
        cat >arena_join.cfg
        if [[ $PLAY == 1 ]]; then cp /opt/arena/player.cfg arena_player.cfg; else : >arena_player.cfg; fi'
    echo "${PLAY:-0}" >"$STATE/player-mode"
    ;;
esac
