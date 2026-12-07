#!/bin/bash
# Second backbone on the pod: SFR-Net / LaMa generator, fine-tuned from the released ISTD+ weights.
export MIB_HANDOFF=/workspace/mib/MakeItBelong/MakeItBelong_Code_Handoff_20261016/project MIB_DATA=/workspace/data/desobav2
cd /workspace/qarf-rasm && git pull -q && git submodule update --init -q
pip install -q omegaconf scikit-image 2>&1 | tail -1
mkdir -p /workspace/pretrained && [ -f /workspace/pretrained/sfrnet_istd_plus.pth ] || \
  wget -q -O /workspace/pretrained/sfrnet_istd_plus.pth https://huggingface.co/Donghyun99/SFRNet/resolve/main/sfrnet_istd_plus.pth
ls -la /workspace/pretrained
# container CPU quota (nproc reports the host's cores on RunPod)
QUOTA=$(awk '{ if ($1=="max") print 0; else printf "%d", $1/$2 }' /sys/fs/cgroup/cpu.max 2>/dev/null || echo 0)
[ "${QUOTA:-0}" -gt 0 ] || QUOTA=8
WORKERS=${WORKERS:-$(( QUOTA > 4 ? QUOTA - 2 : 2 ))}
echo "cpu quota $QUOTA -> workers $WORKERS"
COMMON="--mib --arch sfrnet --size 256 --epochs 10 --bs 8 --workers $WORKERS --lr 1e-4 --seed 0 --init_backbone /workspace/pretrained/sfrnet_istd_plus.pth"
mkdir -p /workspace/runs /workspace/results
echo "=== SFRNET START $(date)"
python -W ignore train.py $COMMON --out /workspace/runs/sfrnet --no_qarf > /workspace/runs/sfrnet.log 2>&1
echo "=== sfrnet done $(date)"
python -W ignore train.py $COMMON --out /workspace/runs/sfrnet_qarf > /workspace/runs/sfrnet_qarf.log 2>&1
echo "=== sfrnet_qarf done $(date)"
for r in sfrnet sfrnet_qarf; do python -W ignore eval.py --root /workspace/data/test200 --ckpt /workspace/runs/$r/last.pth --out /workspace/results/$r.json --save_dir /workspace/results/img_$r 2>&1 | tail -2; done
python -W ignore eval.py --compare /workspace/results/sfrnet_qarf.json /workspace/results/sfrnet.json --by_version | tee /workspace/results/compare_sfrnet_qarf_vs_sfrnet.txt
echo "=== SFRNET PAIR EVALUATED $(date)"
python -W ignore train.py $COMMON --out /workspace/runs/sfrnet_local --mode local > /workspace/runs/sfrnet_local.log 2>&1
python -W ignore eval.py --root /workspace/data/test200 --ckpt /workspace/runs/sfrnet_local/last.pth --out /workspace/results/sfrnet_local.json 2>&1 | tail -2
python -W ignore eval.py --compare /workspace/results/sfrnet_local.json /workspace/results/sfrnet.json --by_version | tee /workspace/results/compare_sfrnet_local_vs_sfrnet.txt
python -W ignore eval.py --compare /workspace/results/sfrnet_qarf.json /workspace/results/sfrnet_local.json --by_version | tee /workspace/results/compare_sfrnet_qarf_vs_local.txt
echo "=== SFRNET ALL DONE $(date)"
