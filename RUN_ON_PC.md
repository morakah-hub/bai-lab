# Running bai lab on the desktop (i7-10700K, RTX 3060 Ti, 16 GB)

## Step 1: get the PC the software

Pick one of these. **A is the easiest.**

**A. Use your phone's internet (no Wi-Fi adapter needed)**
1. Plug your phone into the PC with a USB cable.
2. Android: Settings › Network & internet › Hotspot & tethering › turn on **USB tethering**. The PC gets internet right away, usually with no driver needed.
   - iPhone: Personal Hotspot over USB needs Apple's driver on Windows. If it doesn't connect, use B or C.
3. Download Python 3.13 (64-bit) from python.org on the PC and install it. Tick "Add python.exe to PATH".
4. Copy the `bai-lab` folder onto the PC (flash drive, or download it). Go to step 2.

**B. An Ethernet cable** from your router to the PC works the same way as A.

**C. Flash drive only (fully offline)**
1. On the **laptop**, in the `bai-lab` folder:
   ```
   powershell -ExecutionPolicy Bypass -File scripts\prepare_flashdrive.ps1
   ```
   This downloads PyTorch with GPU support plus numpy and matplotlib into `wheels\`, about 3 GB.
2. On the laptop, also download the **Python 3.13 Windows installer (64-bit)** from python.org into the `bai-lab` folder.
3. Copy the whole `bai-lab` folder to the flash drive, then onto the PC (for example to `C:\bai-lab`).
4. On the PC, run the Python installer. Tick "Add python.exe to PATH".

The laptop has Python 3.13, so the wheels are for 3.13. The PC must use the same version, or the offline install fails.

**The NVIDIA driver:** open PowerShell on the PC and type `nvidia-smi`. If it prints a table with "RTX 3060 Ti", you're set. If it says "not recognized", download the GeForce driver for the 3060 Ti from nvidia.com (on the laptop if needed), install it on the PC, and restart.

## Step 2: setup (once)

Open PowerShell in the `bai-lab` folder on the PC:
```
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```
It creates `.venv`, installs from `wheels\` if that folder exists (otherwise from the internet), checks the GPU and runs the 5 checks.

Look for **`CUDA: yes, NVIDIA GeForce RTX 3060 Ti`** in the output. If it says `CUDA: NOT available`, everything still runs, just on the CPU.

## Step 3: run

The standard experiments are already done (in the cloud workspace, on CPU): digits with 3 seeds, MNIST with 1 seed, and evolution at 2,000 generations with 3 seeds. The scripts skip finished runs, so the PC is for **bigger** jobs:

| command | what it does | time on the PC (estimate) |
|---|---|---|
| `.venv\Scripts\python.exe -m bailab.grid --dataset mnist --seeds 1 2` | MNIST with 2 more seeds, so the numbers have error bars | a few hours |
| the big STDP run under "Bigger brains" below | 6,400 self-taught neurons, to break the 83% feature ceiling | a few hours |
| `scripts\run_everything.ps1` | re-checks everything, then rebuilds the report | minutes (all skipped) |

- You can stop any run with Ctrl+C and start it again. Finished runs are skipped.
- Keep the window open and the PC from sleeping (Settings › System › Power › Sleep: Never, while it runs).
- To watch the GPU working, run `nvidia-smi -l 5` in a second window.

## Step 4: bring the results back

Copy these two from the PC's `bai-lab` folder back into the laptop's `bai-lab` folder:
- `results\` (all the .json files and `results\figures\`)
- `RESULTS.md`

Then tell me, and I'll read them and write up what happened.

## When to use the PC rather than the laptop

- **Digits:** the laptop is fine. Each run takes seconds to a minute.
- **MNIST:** use the PC. The spiking runs repeat 20-25 time steps for each of 60,000 images, which is too slow on the laptop.
- **Bigger brains:** more STDP neurons (Diehl & Cook used 6,400 to reach 95% on MNIST), or longer evolution. Use the PC. Example:
  ```
  .venv\Scripts\python.exe -m bailab.run --dataset mnist --features stdp --n-feat 6400 --stdp-epochs 3 --learner agrel_sleep --set eta=0.05 --epochs 5 --tag big
  ```
