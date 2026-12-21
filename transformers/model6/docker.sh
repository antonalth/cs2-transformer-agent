#!/bin/bash
# Host launcher for isolated short checks. No devices unless the GPU action is requested.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$root/tmp_model6
image=${M6_IMAGE:-sha256:36f9b4f8758d6a21b8f86268ef0428d442ce9955914cf974fa2244c16f507880}
action=${1:?expected model7-test,head-probe,heads,wsd-check,wsd,seven-score,seven-real,seven-prepare,seven-index,seven,test,check,sim,build,build-pov,build-mesh,build-character,build-viewmodel,bake-viewmodel,bake-characters,bake-players,build-transfer,build-loop,build-parity,loop-parity,index,alignment,baseline,overfit,replay,verify,subset,ticks64,video-cache,bake,render,bench-render,compare,evaluate,score,benchmark,pilot,bc,ddp,loop4,plan-score,teacher,perception,recovery,teacher-score,teacher-adapt,teacher-loop,horizon,pov,mesh,pov-data,fidelity,student or student-compare}
shift
name=model6-$action
if [[ $action == wsd && ${1:-} == bench ]]; then name+=-bench; fi
if [[ ($action == bake || $action == build-scoped) && $# -gt 0 ]]; then name=$name-$1; fi
case "$action" in
    horizon|pov|mesh|fidelity|student|teacher|teacher-*|perception|recovery) name=$name-${M6_GPU:?choose a free device} ;;
esac
docker ps --filter name=model6 --format '{{.Names}} {{.Status}}'
mkdir -p "$work/build"
flags=(--rm --pull=never --name "$name" --network none --user "$(id -u):$(id -g)"
       --cap-drop=ALL --security-opt no-new-privileges --read-only --tmpfs /tmp:rw,exec,size=2g
       --cpus=6 --memory=16g --pids-limit=128 -e USER=model6 -e HOME=/tmp
       -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1
       -e HF_HUB_OFFLINE=1 -e RAYON_NUM_THREADS=2 -e POLARS_MAX_THREADS=2
       -e PYTHONPATH=/work/lib -v "$root/transformers/model6:/code/model6:ro" -w /code
       --entrypoint /usr/bin/timeout)
case "$action" in
    heads|wsd-check|wsd|seven-score|seven|render|bench-render|pilot|bc|compare|evaluate|score|benchmark|ddp|loop4|plan-score|perception|recovery|teacher|teacher-score|teacher-adapt|teacher-loop|student|horizon|pov|mesh|fidelity|loop-parity)
        if [[ $action == heads || $action == wsd || $action == seven-score || $action == seven || $action == ddp || $action == loop4 ]]; then
            flags+=(--gpus all --cpus=16 --memory=56g --pids-limit=1024 --shm-size=6g
                    -e NCCL_SOCKET_IFNAME=lo -e NCCL_IB_DISABLE=1)
        else
            flags+=(--gpus "device=${M6_GPU:?choose a free device}" --pids-limit=512)
        fi
        flags+=(-e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics)
        if [[ $action != benchmark ]]; then
            flags+=(-v "${M6_ASSETS:-$work/export}:/assets:ro")
        fi ;;
    *) flags+=(-e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=) ;;
esac
if [[ $action == build-perception || $action == build-scoped || $action == build-transfer || $action == build-ffa || $action == build-examples || $action == build-eval || $action == build-curriculum || $action == build-team || $action == build-dm || $action == build-rounds || $action == model7-test || $action == sim || $action == build || $action == build-pov || $action == build-mesh || $action == build-character || $action == build-viewmodel || $action == bake-viewmodel || $action == bake-characters || $action == bake-players || $action == build-loop || $action == build-parity || $action == bake ]]; then
    flags+=(-v "$root/cs2.c:/sim:ro")
elif [[ $action == scoped-replay ]]; then
    seven=${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}
    mkdir -p "$seven/scoped-v5"
    flags+=(-v "$work/lib:/work/lib:ro" -v "$seven:/seven:ro" -v "$seven/scoped-v5:/scoped"
            -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}:/archive:ro")
else
    flags+=(-v "$work:/work" -v "${M6_DATA:-/mnt/trainingdata/dataset0}:/data:ro")
fi
if [[ $action =~ ^(heads|wsd|seven-score|seven|overfit|pilot|compare|evaluate|score|benchmark|bc|ddp|loop4|plan-score|perception|recovery|student|horizon|pov|mesh|fidelity)$ ]]; then
    flags+=(-v "$root/cache/hf/hub/models--facebook--dinov3-vits16-pretrain-lvd1689m:/vision:ro")
    vision=/vision/snapshots/114c1379950215c8b35dfcd4e90a5c251dde0d32
fi
case $action in
    test-scoped) flags+=(-v "$root/cs2.c:/sim:ro")
                 cmd=(bash /code/model6/test_scoped.sh) ;;
    build-perception) mkdir -p "$work/build-perception"
                  M6_TIMEOUT=${M6_TIMEOUT:-1200}
                  flags+=(-v "$work/optix-dev:/optix:ro" -v /usr/local/cuda-12.9:/usr/local/cuda:ro
                          -v "$work/build-perception:/out" -e M7_LABELS=1 --cpus=16 --memory=48g)
                  if (( $# == 0 )); then set -- viewmodel team eval; fi; cmd=(bash /code/model6/build_scoped.sh) ;;
    build-scoped) mkdir -p "$work/build-scoped"
                  M6_TIMEOUT=${M6_TIMEOUT:-1800}
                  flags+=(-v "$work/optix-dev:/optix:ro" -v /usr/local/cuda-12.9:/usr/local/cuda:ro
                          -v "$work/build-scoped:/out" --cpus=16 --memory=48g)
                  cmd=(bash /code/model6/build_scoped.sh) ;;
    scoped-replay) M6_TIMEOUT=${M6_TIMEOUT:-5400}
                   flags+=(--cpus=80 --memory=225g --pids-limit=4096)
                   cmd=(python -um model6.scoped_replay) ;;
    head-probe) flags+=(-e OMP_NUM_THREADS=6)
                cmd=(python -um model6.head_probe) ;;
    heads) flags+=(-v "${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}:/seven:ro"
                   -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}:/archive:ro" -e GLOO_SOCKET_IFNAME=lo)
           cmd=(python -um torch.distributed.run --master-addr=127.0.0.1 --master-port=29479
                --nproc-per-node=4 --module model6.head_bench "$vision") ;;
    wsd|seven-score|seven|seven-prepare|seven-index|seven-real)
        out=${M6_SEVEN:-/mnt/trainingdata/model6-features/seven}
        mkdir -p "$out"
        flags+=(-v "$out:/seven" -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}:/archive:ro")
        case "$action" in
            seven-prepare) flags+=(--cpus=64 --memory=168g --pids-limit=2048)
                cmd=(python -um model6.seven_prepare) ;;
            seven-real) flags+=(--cpus=12 --memory=28g)
                cmd=(python -um model6.seven_real) ;;
            seven-index) cmd=(python -um model6.seven_index) ;;
            wsd|seven|seven-score) flags+=(--memory=110g --cpus=24)
                cmd=(python -um torch.distributed.run --master-addr=127.0.0.1 --master-port=29473
                     --nproc-per-node=4 --module "model6.${action//-/_}" "$vision") ;;
        esac ;;
    pov-data) flags+=(-v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}:/archive:ro")
              cmd=(python -um model6.pov_data /work /data) ;;
    ticks64) flags+=(--cpus=24 --pids-limit=512 --memory=72g
                     -v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}:/archive:ro")
        cmd=(python -um model6.ticks64 /work /archive /data) ;;
    video-cache) flags+=(--cpus=12 --pids-limit=384)
        cmd=(python -um model6.prepare_video /data /work) ;;
    subset) flags+=(-v "${OPENCS2_ROOT:-/mnt/trainingdata/opencs2}:/archive:ro")
        cmd=(python -um model6.subset /archive /work) ;;
    wsd-check) cmd=(python -m model6.wsd_check) ;;
    test) cmd=(python -m unittest -v model6.test_model6 model6.test_seven model6.test_wsd model6.test_action_heads) ;;
    check) cmd=(python -m model6.check_pilot /work) ;;
    model7-test)
        [[ -f $root/cs2.c/src/model6/loop.cu ]] || {
            echo "Clone the simulator fork into cs2.c first. See README.md." >&2
            exit 2
        }
        if [[ -d $work/lib ]]; then flags+=(-v "$work/lib:/work/lib:ro"); fi
        cmd=(bash -ec '
            (cd /sim && sha256sum --quiet --check /code/model6/adapter.sha256)
            bash /code/model6/sim_cpu.sh
            python -m unittest model6.test_pro_monitor model6.test_pro_sampling \
                model6.test_pro_supervision model6.test_pro_sft \
                model6.test_quick_sensory model6.test_team_study
        ') ;;
    sim) cmd=(bash /code/model6/sim_cpu.sh) ;;
    loop-parity) cmd=(/work/build/loop_parity /assets/de_dust2.cs2map) ;;
    build-transfer|build-ffa|build-examples|build-eval|build-curriculum|build-team|build-dm|build-rounds|build|build-pov|build-mesh|build-character|build-viewmodel|bake-viewmodel|bake-characters|bake-players|build-loop|build-parity)
        flags+=(-v "$work/optix-dev:/optix:ro" -v /usr/local/cuda-12.9:/usr/local/cuda:ro -v "$work/build:/out")
        if [[ $action == bake-characters || $action == bake-viewmodel ]]; then
            source_dir=${M6_CHARACTERS:-$HOME/cs2-character-models}
            [[ -d $source_dir ]] || { echo "Missing character directory $source_dir" >&2; exit 1; }
            flags+=(-v "$source_dir:/characters:ro")
        fi
        cmd=(bash /code/model6/build_render.sh "$action") ;;
    bake)
        out=${M6_EXPORT:-$work/export}
        mkdir -p "$out"
        flags+=(--memory=48g --pids-limit=512 -v "$out:/export" -v "$work/vrf:/vrf:ro"
                -v "${M6_STEAM:-/mnt/trainingdata/cs2-steam/install}:/steam:ro" -v "$work/lib:/work/lib:ro")
        cmd=(bash /code/model6/bake_dust2.sh) ;;
    index)
        flags+=(-v "$root/tmp/bad_pov_review_decisions.csv:/reviews.csv:ro")
        cmd=(python -m model6.index /data /work --reviews /reviews.csv) ;;
    alignment) cmd=(python -m model6.alignment /data /work) ;;
    replay)
        flags+=(-v "${M6_DEMOS:-$work/demo_input}:/inbox:ro")
        cmd=(python -m model6.replay /inbox /work/scenes) ;;
    verify) cmd=(python -m model6.verify_replay /data) ;;
    baseline)
        flags+=(-v "$root/transformers/model5:/legacy:ro"
                -v "$root/experiments_out/e122_decay/380M_30ep_17k/checkpoints/e122_decay_380M_30ep_17k:/checkpoints:ro"
                -v "$root/cache/hf/hub/models--facebook--dinov3-vits16plus-pretrain-lvd1689m:/vision:ro")
        cmd=(python -u -m model6.baseline /data /work /legacy /checkpoints
             /vision/snapshots/c93d816fc9e567563bc068f01475bec89cc634a6) ;;
    overfit) cmd=(python -u -m model6.bc /data /work "$vision" /work/overfit.json --overfit --steps 16) ;;
    benchmark) cmd=(python -um model6.benchmark "$vision") ;;
    compare) cmd=(python -um model6.compare_views /data /work "$vision" /assets/de_dust2.cs2map) ;;
    evaluate) cmd=(python -um model6.evaluate /data /work "$vision" /assets/de_dust2.cs2map) ;;
    score) cmd=(python -um model6.score /work "$vision" /assets/de_dust2.cs2map) ;;
    loop4) cmd=(bash /code/model6/loop4.sh /work "$vision" /assets/de_dust2.cs2map) ;;
    horizon|pov|mesh|fidelity) cmd=(python -um "model6.$action" /work "$vision" /assets/de_dust2.cs2map) ;;
    student-compare) cmd=(python -um model6.student_compare /work/student) ;;
    student) flags+=(--memory=40g
                -v "$root/cache/hf/hub/models--facebook--dinov3-vits16plus-pretrain-lvd1689m:/vision-plus:ro")
             if [[ -n ${M6_FEATURE_CACHE:-} ]]; then
                 mkdir -p "$M6_FEATURE_CACHE"
                 flags+=(-v "$M6_FEATURE_CACHE:/feature-cache")
             fi
             cmd=(python -um model6.student /work "$vision" /assets/de_dust2.cs2map) ;;
    teacher-adapt) cmd=(python -um model6.teacher_adapt) ;;
    teacher-score) cmd=(python -um model6.teacher_score) ;;
    teacher-loop) cmd=(python -um model6.teacher_loop /work /assets/de_dust2.cs2map) ;;
    teacher) cmd=(python -um model6.teacher) ;;
    recovery) cmd=(python -um model6.recovery "$vision") ;;
    perception) cmd=(python -um model6.perception "$vision") ;;
    plan-score) cmd=(python -um model6.plan_score /work "$vision" /assets/de_dust2.cs2map) ;;
    bc) cmd=(python -um model6.train_replay /work "$vision" /assets/de_dust2.cs2map) ;;
    ddp) cmd=(python -um torch.distributed.run --master-addr=127.0.0.1 --master-port=29473 --nproc-per-node=4
              --module model6.train_replay /work "$vision" /assets/de_dust2.cs2map) ;;
    render|bench-render)
        scene=${1:?supply scene filename in tmp_model6/scenes}
        shift
        module=render
        if [[ $action == bench-render ]]; then module=bench_render; fi
        cmd=(python -m "model6.$module" "/work/scenes/$scene" /work/build/libm6render.so /assets/de_dust2.cs2map) ;;
    pilot) cmd=(python -u -m model6.bc /data /work "$vision" /work/pilot.json --device cuda
                --scene /work/scenes --asset /assets/de_dust2.cs2map --library /work/build/libm6render.so) ;;
    *) echo "unknown action $action" >&2; exit 2 ;;
esac
exec docker run "${flags[@]}" "$image" --kill-after=10 "${M6_TIMEOUT:-360}" "${cmd[@]}" "$@"
