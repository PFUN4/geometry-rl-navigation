#!/usr/bin/env bash
# Can this machine run the pilot? Run it inside the job or container used for training.
set -u
echo "== GPU"; nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version,mig.mode.current --format=csv
if nvidia-smi -L | grep -q MIG; then
  echo "WARNING: this is a MIG slice. NVIDIA does not support graphics on A100 MIG, so Habitat"
  echo "         will probably fail below. Ask for the whole GPU."
fi
echo "== CPU, memory, disk"; nproc; free -h | sed -n 2p; df -h . | tail -1
echo "== Time limit (Slurm only)"; command -v scontrol >/dev/null && scontrol show job "${SLURM_JOB_ID:-}" 2>/dev/null | grep -o "TimeLimit=[^ ]*"
echo "== Rendering and CUDA"
python - <<'PY'
import numpy as np, torch, habitat_sim
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "bf16",
      torch.cuda.is_available() and torch.cuda.is_bf16_supported())
b = habitat_sim.SimulatorConfiguration(); b.scene_id = "NONE"; b.gpu_device_id = 0; b.enable_physics = False
s = habitat_sim.CameraSensorSpec(); s.uuid = "rgb"; s.resolution = [112, 112]
a = habitat_sim.agent.AgentConfiguration(); a.sensor_specifications = [s]
sim = habitat_sim.Simulator(habitat_sim.Configuration(b, [a]))
print("habitat-sim rendered", sim.get_sensor_observations()["rgb"].shape, "on the GPU")
sim.close()
PY
