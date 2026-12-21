#!/bin/bash
# Isolated PPO experiments. Reuse the pinned offline handover image.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$PWD/tmp_model6
mkdir -p "$work/rl"
image=${M6_IMAGE:-sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880}
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}' >&2
flags=(--rm --pull=never --network none --user "$(id -u):$(id -g)" --read-only --cap-drop=ALL
       --security-opt no-new-privileges --tmpfs /tmp:rw,exec,size=2g --cpus=8 --memory=32g
       --pids-limit=512 -e HOME=/tmp -e USER=model6 -e PYTHONDONTWRITEBYTECODE=1
       -e HF_HUB_OFFLINE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e PYTHONPATH=/work/lib
       -v "$PWD/transformers/model6:/code/model6:ro" -w /code -v "$work:/work:ro"
       -v "$work/rl:/out" -v "$work/export:/assets:ro"
       -v "$PWD/cs2.c/src/engine:/engine:ro" -v /usr/share/fonts/opentype/inter:/fonts:ro)
action=${1:?prepare, prefix, pilot, tests, check, report, suite, summarize, scenes, rounds, pairs, priors, team, encounters, dm_probe, dm_eval, dm_report, dm4, dm4_check, record, video, density or team_report}
shift
if [[ $action == sound || $action == sound_gpu || $action == pro_check || ( $action == squad7 && " $* " == *" --stereo "* ) ]]; then
    if [[ $action != squad7 ]]; then M6_REPLAY=scoped-v5; fi
    mkdir -p "$work/audio/reports"
    if [[ ${M7_HRTF:-kemar} == steam ]]; then
        phonon=${M7_PHONON:-/mnt/trainingdata/cs2-steam/install/game/bin/linuxsteamrt64/libphonon.so}
        [[ -s $phonon ]] || { echo "Missing Steam Audio library" >&2; exit 1; }
        flags+=(-e M7_HRTF=steam -v "$phonon:/steam/libphonon.so:ro")
    elif [[ ${M7_HRTF:-kemar} != kemar ]]; then
        echo "Expected M7_HRTF=kemar or steam" >&2; exit 2
    fi
    flags+=(-e M7_SOUND="${M7_SOUND:-physics}" -v "$work/audio/reports:/reports" -v "$PWD/cs2.c:/sim:ro"
            -v "${M6_DATA:-/mnt/trainingdata/dataset0}:/ds:ro"
            -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}/demos:/archive/demos:ro"
            -e POLARS_MAX_THREADS=2 -e RAYON_NUM_THREADS=2 -e PYTHONFAULTHANDLER=1)
fi
seven=${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}
flags+=(-v "$seven:/seven:ro")
if [[ $action == scoped_check || ${M6_REPLAY:-v4} == scoped-v5 ]]; then
    data=$seven/scoped-v5
    build=$work/build-scoped
    # These are read-only overlays. Keep the v4 cursor and libraries reproducible.
    required=("$data/index.json" "$data/rolling67/index.json" "$build/viewmodel/libm6render.so"
              "$build/viewmodel/optix_device.optixir" "$build/team/libm6render.so"
              "$build/team/optix_device.optixir" "$build/team/libeval.so" "$build/team/libeval_sim.so")
    if [[ $action != scoped_check ]]; then
        required+=("$build/team/libteam.so" "$build/curriculum"/{libffa,libffa_examples,libexamples,libprobe,libcurriculum,libtransfer}.so)
    fi
    for path in "${required[@]}"; do
        [[ -s $path ]] || { echo "Missing scoped artifact $path" >&2; exit 1; }
    done
    flags+=(-e M6_REPLAY=scoped-v5 -v "$data/scenes:/archive/scenes:ro"
            -v "$data/native:/seven/native:ro" -v "$data/index.json:/seven/index.json:ro"
            -v "$data/rolling67/index.json:/out/rolling67/index.json:ro"
            -v "$build/team:/work/build/team:ro" -v "$build/curriculum:/work/build/curriculum:ro"
            -v "$build/viewmodel/libm6render.so:/work/build/viewmodel/libm6render.so:ro"
            -v "$build/viewmodel/optix_device.optixir:/work/build/viewmodel/optix_device.optixir:ro")
elif [[ ${M6_REPLAY:-v4} == v4 ]]; then
    flags+=(-v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}/scenes:/archive/scenes:ro")
else
    echo "Expected M6_REPLAY=v4 or scoped-v5" >&2
    exit 2
fi
case "$action" in
    sound) flags+=(-e NVIDIA_VISIBLE_DEVICES=void --memory=60g --cpus=14) ;;
    sound_gpu) gpu=${M6_GPU:-0}
               nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits |
                   awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
               flags+=(--gpus "device=$gpu" --memory=96g --cpus=18 --pids-limit=2048
                       -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
                       -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    scoped_check) gpu=${M6_GPU:-0}
                  nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits |
                      awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
                  flags+=(--gpus "device=$gpu" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics) ;;
    empty64_report|memory64|single_report|coord_report|dm_probe|dm_examples|dm_habits|dm_confirm|dm_human|executor_cpu) flags+=(-e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=12 --cpus=12) ;;
    dm_annotate) flags+=(-e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=8
        -v "/mnt/trainingdata/model6-features/dm64:/cache") ;;
    dm_fit_cpu) flags+=(-e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=6
        -v "/mnt/trainingdata/model6-features/dm64:/cache:ro") ;;
    dm_spatial)
        gpu=${M6_GPU:?choose the device}
        nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits |
            awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu"
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro"
            -v "/mnt/trainingdata/model6-features/dm64:/cache:ro") ;;
    executor|roam_video|dm_cache|dm_bc|dm_score|dm_replay|dm_local|dm_fit|dm_loss|dm_views)
        gpu=${M6_GPU:?choose the device}
        nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits |
            awk '$1<8300 {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu" --memory=72g -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro"
            -v "/mnt/trainingdata/model6-features/dm64:/cache") ;;
    scenes|priors) flags+=(-e NVIDIA_VISIBLE_DEVICES=void -e POLARS_MAX_THREADS=1 -e RAYON_NUM_THREADS=2 -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}/demos:/archive/demos:ro") ;;
    dm_grid) flags+=(-e NVIDIA_VISIBLE_DEVICES=void --cpus=36) ;;
    prepare|report|tests|prefix|summarize|pairs|density|team_report|dm_report|dm_compare|dm_pool|dm_routes|dm_motion|dm_behavior|dm_style|dm_loss_report|dm_film_plan|video|highlights|reel) flags+=(-e NVIDIA_VISIBLE_DEVICES=void) ;;
    dm4_check) flags+=(-e NVIDIA_VISIBLE_DEVICES=void -e GLOO_SOCKET_IFNAME=lo) ;;
    squad69_report|squad65_report|squad66_report|squad67_status|squad67_report|squad68_report|squad68_data) flags+=(-e NVIDIA_VISIBLE_DEVICES=void) ;;
    squad67_index) flags+=(-e NVIDIA_VISIBLE_DEVICES=void --cpus=14 --memory=56g) ;;
    squad7_report) flags+=(-e NVIDIA_VISIBLE_DEVICES=void --memory=56g) ;;
    dm4|dm_search|dm_ppo|coord|single_cache|single|single_fit|empty64|squad65|squad66|squad66_probe|squad66_vision|squad66_routes|squad68|squad69|squad69_data|squad69_full|squad7|squad67_cache|squad67|squad65_cache)
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
        devices=all
        if [[ ${M6_GPU:-all} =~ ^[0-3]$ && ( $action == squad69 || ( $action == dm_ppo && " $* " == *" --single-gpu "* ) ) ]]; then
            workers=1
            devices="device=$M6_GPU"
            nvidia-smi -i "$M6_GPU" --query-gpu=memory.used --format=csv,noheader,nounits |
                awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
        else
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
                awk '$1>1000 {exit 1} END{if(NR!=4)exit 1}'
        fi
        memory=80g; if [[ $action == squad69* || $action == squad7 ]]; then memory=200g; fi
        if [[ $action == squad7 ]]; then flags+=(-e PYTORCH_ALLOC_CONF=expandable_segments:True); fi
        flags+=(--gpus "$devices" --cpus=24 --memory="$memory" --pids-limit=2048 --shm-size=6g
            -e NCCL_SOCKET_IFNAME=lo -e NCCL_IB_DISABLE=1 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    pro_check)
        gpu=${M6_GPU:?choose the evaluation device}
        minimum_free=7200
        if [[ ${1:-} == duel || ${1:-} == sft || ${1:-} == routing ]]; then
            minimum_free=9600
            # The step 730 jobs use a separate 10.5% PyTorch memory ceiling.
            if [[ ${1:-} == sft && " $* " == *" --step 730 "* ]]; then
                minimum_free=6400
                if [[ $2 == cache || $2 == train ]]; then minimum_free=4300; fi
            fi
            flags+=(-v /mnt/trainingdata/model6-features/dm64:/cache:ro -e PYTORCH_ALLOC_CONF=expandable_segments:True)
        fi
        if [[ ${1:-} == temperature || ${1:-} == combat || ${1:-} == record ]]; then minimum_free=9200; fi
        nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits |
            awk -v limit="$minimum_free" '$1<limit {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu" --memory=54g --cpus=8 --pids-limit=1024
            -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    dm_eval|record)
        # A separate, inference-only path with a mapped model pack and one
        # simulated world. The regular training/evaluation guard stays intact.
        gpu=${M6_GPU:?choose the evaluation device}
        nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits |
            awk '$1<5100 {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    pilot|check|suite|rounds|team|encounters)
        gpu=${M6_GPU:-0}
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
        nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000 {exit 1} END{if(NR!=1)exit 1}'
        flags+=(--gpus "device=$gpu" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
            -v "$PWD/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro") ;;
    *) exit 2 ;;
esac
program=(-m "model6.rl_${action}")
if [[ $action == pro_check && ${1:-} == record ]]; then
    shift
    program=(-m model6.pro_record)
elif [[ $action == pro_check && ${1:-} == routing ]]; then
    shift
    program=(-m model6.pro_routing)
elif [[ $action == pro_check && ${1:-} == checkpoint ]]; then
    shift
    program=(-m unittest model6.test_pro_sft.Supervision.test_checkpoint_offload)
elif [[ $action == pro_check && ${1:-} == sft ]]; then
    shift
    program=(-m model6.pro_sft)
elif [[ $action == pro_check && ${1:-} == duel ]]; then
    shift
    program=(-m model6.pro_duel)
elif [[ $action == pro_check && ${1:-} == combat ]]; then
    shift
    program=(-m model6.pro_combat)
elif [[ $action == pro_check && ${1:-} == temperature ]]; then
    shift
    program=(-m model6.pro_temperature)
elif [[ $action == pro_check ]]; then
    program=(-m model6.pro_ppo --live-check --stereo)
elif [[ $action == sound && ${1:-} == tests ]]; then
    program=(-m unittest model6.test_audio_mixer model6.test_audio_ambient model6.test_sound
             model6.test_squad7 model6.test_squad69 model6.test_scoped)
    shift
elif [[ $action == sound || $action == sound_gpu ]]; then
    case "${1:-}" in
        sound_steam|sound_fit|sound_diagnostics|sound_recorded|sound_prepare|sound_compare|sound_bench|test_sound|test_audio_mixer|test_audio_ambient|sound_calibration|team_study_probe) ;;
        *) echo "Choose a sound module" >&2; exit 2 ;;
    esac
    program=(-m "model6.${1:?sound module}")
    shift
elif [[ $action == scoped_check ]]; then
    program=(-m model6.test_scoped)
elif [[ $action == squad7 ]]; then
    module=model6.rl_squad7
    if [[ ${1:-} == ppo ]]; then
        shift
        module=model6.pro_ppo
    fi
    if [[ ${1:-} == study ]]; then
        shift
        module=model6.team_study
    fi
    if [[ ${1:-} == pilot ]]; then
        shift
        module=model6.quick_team
        cache=/dev/shm/m7-pilot-$(id -u)
        mkdir -p -m 700 "$cache"
        flags+=(-v "$cache:/pilot")
    fi
    program=(-m torch.distributed.run --master-addr=127.0.0.1 --master-port=29470 --nproc-per-node=4 -m "$module")
elif [[ $action == squad7_report ]]; then
    if [[ ${1:-} == sft_pair ]]; then
        shift
        program=(-m model6.pro_sft_pair_report)
    elif [[ ${1:-} == sft ]]; then
        shift
        flags+=(-e OMP_NUM_THREADS=5 -v /mnt/trainingdata/model6-features/dm64:/cache:ro)
        program=(-m model6.pro_sft_report)
    elif [[ ${1:-} == duel ]]; then
        shift
        flags+=(-e OMP_NUM_THREADS=5 -v /mnt/trainingdata/model6-features/dm64:/cache:ro)
        program=(-m model6.pro_duel_report)
    elif [[ ${1:-} == pro_contacts ]]; then
        shift
        flags+=(-e OMP_NUM_THREADS=5 -v /mnt/trainingdata/model6-features/dm64:/cache:ro)
        program=(-m model6.pro_contacts)
    elif [[ ${1:-} == pro_combat ]]; then
        shift
        program=(-m model6.pro_combat_report)
    elif [[ ${1:-} == pro_temperature ]]; then
        shift
        program=(-m model6.pro_temperature_report)
    elif [[ ${1:-} == study ]]; then
        shift
        program=(-m model6.team_study_report)
    elif [[ ${1:-} == pro_ddp ]]; then
        shift
        flags+=(-e OMP_NUM_THREADS=3 --cpus=14 --memory=66g --shm-size=4g -e GLOO_SOCKET_IFNAME=lo)
        program=(-m torch.distributed.run --master-addr=127.0.0.1 --master-port=29477 --nproc-per-node=4 -m model6.pro_check)
    elif [[ ${1:-} == pro_video ]]; then
        shift
        program=(-m model6.pro_video)
    elif [[ ${1:-} == pro_progress ]]; then
        shift
        program=(-m model6.pro_progress)
    elif [[ ${1:-} == pro_gradient ]]; then
        shift
        flags+=(-e OMP_NUM_THREADS=8)
        program=(-m model6.pro_check)
    elif [[ ${1:-} == pro_tests ]]; then
        shift
        program=(-m unittest model6.test_pro_monitor model6.test_pro_sampling model6.test_pro_supervision model6.test_pro_sft)
    elif [[ ${1:-} == study_tests ]]; then
        shift
        program=(-m unittest model6.test_quick_sensory model6.test_team_study)
    elif [[ ${1:-} == pilot_tests ]]; then
        shift
        program=(-m unittest model6.test_quick_sensory)
    elif [[ ${1:-} == pilot ]]; then
        shift
        program=(-m model6.quick_report)
        flags+=(-v "/dev/shm/m7-pilot-$(id -u):/pilot:ro")
    else
        program=(-m model6.rl_squad7 report)
    fi
elif [[ $action == empty64_report ]]; then
    program=(-m model6.rl_empty64 --report)
elif [[ $action == squad69_report ]]; then
    program=(-m model6.squad69_report)
elif [[ $action == executor_cpu ]]; then
    program=(-m model6.rl_executor)
elif [[ $action == tests ]]; then
    program=(-m unittest model6.rl_tests model6.test_model6 model6.test_rounds model6.test_team model6.test_transfer model6.test_human model6.test_executor model6.test_slow model6.test_routes model6.test_roam model6.test_coord model6.test_single model6.test_squad65 model6.test_squad66 model6.test_squad67 model6.test_squad68 model6.test_squad69)
elif [[ $action == dm_annotate ]]; then
    program=(-m model6.rl_dm_cache --annotate)
elif [[ $action == dm_fit_cpu ]]; then
    program=(-m model6.rl_dm_fit --cpu)
elif [[ $action == dm_replay ]]; then
    program=(-m model6.rl_dm_score --video)
elif [[ $action == dm_loss_report ]]; then
    program=(-m model6.rl_dm_loss --report)
elif [[ $action == dm_film_plan ]]; then
    program=(-m model6.rl_dm_views --plan)
elif [[ $action == squad66 || $action == squad66_probe || $action == squad66_vision || $action == squad66_routes || $action == squad68 || $action == squad69 || $action == squad69_data || $action == squad69_full || $action == squad67_cache || $action == squad67 || $action == squad65 || $action == squad65_cache || $action == dm4 || $action == dm4_check || $action == dm_search || $action == dm_ppo || $action == coord || $action == single || $action == single_cache || $action == single_fit || $action == empty64 ]]; then
    program=(-m torch.distributed.run --master-addr=127.0.0.1 --master-port=29469 --nproc-per-node="${workers:-4}"
        -m "model6.rl_${action}")
fi
exec docker run "${flags[@]}" --name "model6-rl-$action-${M6_GPU:-cpu}" --entrypoint /usr/bin/timeout "$image" \
    --kill-after=10 "${M6_TIMEOUT:-900}" python -u "${program[@]}" "$@"
