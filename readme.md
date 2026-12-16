# Metamizer: a versatile neural optimizer for fast and accurate physics simulations [ICLR '25]

<h4 align="center">

[Nils Wandel](https://cg.cs.uni-bonn.de/person/dr-nils-wandel), [Stefan Schulz](https://cg.cs.uni-bonn.de/person/m-sc-stefan-schulz), [Reinhard Klein](https://cg.cs.uni-bonn.de/person/prof-dr-reinhard-klein)

[![arXiv](https://img.shields.io/badge/arXiv-2501.16764-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2410.19746)
[![Project page](https://img.shields.io/badge/Project-Page-brightgreen)](https://wandeln.github.io/Metamizer_webpage/)

![image](imgs/Teaser.png)

All of the depicted results were produced by the same neural model that is provided in this repository. PDEs marked in red were not considered during training.

</h4>

This Github repository provides code and pretrained models for [Metamizer: a versatile neural optimizer for fast and accurate physics simulations](https://wandeln.github.io/Metamizer_webpage/).
If you have questions, feel free to contact me (wandeln@cs.uni-bonn.de).


## Install

To run Metamizer, please clone this git repository:

``` bash
git clone https://github.com/wandeln/Metamizer
```


Metamizer uses [uv](https://docs.astral.sh/uv/) to manage its Python environment (no conda needed).
Install uv once (see the [uv docs](https://docs.astral.sh/uv/getting-started/installation/) for other options):

``` bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: brew install uv
```

Then, from the repository folder, create the virtual environment (`.venv/`) with the exact versions pinned in `uv.lock`:

``` bash
cd Metamizer
uv sync
```

You can then either prefix every command with `uv run` (e.g. `uv run python test_visualize_poisson.py`), or activate the environment once with `source .venv/bin/activate` and call `python` directly as in the commands below.

Optional extras for the solver comparison in `test_solver_laplace.py`:

``` bash
uv sync --extra benchmarks        # scikit-sparse (needs SuiteSparse: brew install suite-sparse / apt install libsuitesparse-dev)
uv sync --extra cuda-benchmarks   # CuPy GPU solvers (Nvidia GPUs only)
```

If you prefer plain `venv` + `pip` over uv:

``` bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(`requirements.txt` is generated from `uv.lock` with `uv export --no-hashes --no-dev --format requirements-txt -o requirements.txt`.)

### GPU acceleration (CUDA, Apple Silicon / Metal, or CPU)

By default, Metamizer picks the best available device automatically (`--device=auto`):

1. `cuda` on machines with an Nvidia GPU (the Linux PyTorch wheels installed by uv already include CUDA 12),
2. `mps` on Apple Silicon Macs (M1/M2/M3/M4...), which runs on the GPU through Apple's Metal Performance Shaders,
3. `cpu` otherwise.

You can force a device with `--device=cuda`, `--device=mps` or `--device=cpu` (the old `--cuda=f` flag still works and forces the CPU).
The selected device and data type are printed at start-up.

Notes for Mac users:

* MPS requires an Apple Silicon Mac. Current PyTorch wheels for macOS need macOS 14 (Sonoma) or newer.
* Metal does not support 64-bit floats, so on `mps` the simulations run in `float32` instead of the default `float64` (`--dtype=auto`). The visual results are the same, but the loss of the Laplace benchmark bottoms out around 1e-15 instead of 1e-32, so for the high-precision numbers of `test_solver_laplace.py` use `--device=cpu` (or a CUDA GPU).
* All operations used by Metamizer should be supported by Metal in recent PyTorch versions. If you ever get a `NotImplementedError` mentioning MPS, run `export PYTORCH_ENABLE_MPS_FALLBACK=1` before starting the script so that the missing operation runs on the CPU.

## Physics Simulations

We provide a pre-trained model so you can get started right away with some physics simulations.  
If you want to train your own Metamizer models, more information is provided further below.

If you don't have a GPU at hand, Metamizer will run on the CPU automatically (or append "```--device=cpu```" to any of the following commands).

### Saving videos / running without windows

Every `test_visualize_*.py` script can save its main visualization as a video with `--video` (`.mp4`, or `.gif`).
Add `--display=f` to run without opening any window (faster, also works over SSH):

``` bash
python test_visualize_wave.py --average_sequence_length=200 --iterations_per_timestep=20 --c=2 --display=f --video=videos/wave.mp4
```

`--video_fps` sets the frame rate (default 25) and `--video_dpi` the resolution of the frames. The video is finalized when the script ends, also when you stop it with Ctrl+C (the Poisson and Burgers demos run until stopped). No separate ffmpeg install is needed: it comes with the `imageio-ffmpeg` package.


### Laplace / Poisson Equation

To visualize the optimization process for the Laplace equation (see e.g. Figure 4 of preprint), call:

``` bash
python test_visualize_poisson.py --average_sequence_length=100
```

By uncommenting line 44, you can visualize this optimization process also for the Poisson equation (see e.g. Figure 12 of preprint)

### Advection-Diffusion Equation

To simulate the advection-diffusion equation (see e.g. Figure 11 of preprint), call:

``` bash
python test_visualize_diffusion.py --average_sequence_length=300 --iterations_per_timestep=10 --D=0.1
```

For all time-dependent PDEs, you can specify the number of iterations per timestep using the "```--iterations_per_timestep```" parameter.  
By changing "```--D```", you can set different diffusivity parameters.


### Wave Equation

To simulate the wave equation (see e.g. Figure 7 of preprint), call:

``` bash
python test_visualize_wave.py --average_sequence_length=200 --iterations_per_timestep=20 --c=2
```

By changing "```--c```", you can set different wave propagation speeds.

### Navier-Stokes Equation

To simulate the Navier-Stokes equation (see e.g. Figure 8 of preprint), call:

``` bash
python test_visualize_fluid.py --average_sequence_length=200 --iterations_per_timestep=20 --mu=0.1 --rho=4
```

By changing "```--mu```" and "```--rho```", you can set different viscosity and density parameters of the fluid.

### Burgers Equation

To simulate the Burgers equation (see e.g. Figure 10 of preprint), call:

``` bash
python test_visualize_burgers.py --average_sequence_length=100 --iterations_per_timestep=20 --mu=0.3
```

By changing "```--mu```", you can set different viscosity parameters.

### Cloth Simulation

To simulate cloth (see e.g. Figure 9 of preprint), call:

``` bash
python test_visualize_cloth.py --average_sequence_length=1000 --iterations_per_timestep=10 --stiff=1000 --shear=10 --bend=0.01
```

By changing "```--stiff```", "```--shear```" and "```--bend```", you can set stiffness, shearing and bending parameters of the cloth.


## Quantitative Results

To recreate the quantitative comparison to other gradient based optimizers (Adam, Adagrad, RMSprop, ...) and iterative sparse linear system solvers (minres, gcrotmk, gmres, ...) on a 100x100 grid (see Figure 6 of preprint), run:

``` bash
python test_solver_laplace.py
```

To recreate the quantitative comparison on a 400x400 grid (see Figure 13 of preprint), run:

``` bash
python test_solver_laplace.py --width=400 --height=400 --load_date_time="2024-09-23 09:01:08"
```

Remark: depending on your hardware, the timings might look different. We used an AMD Ryzen 9 7950X 16-Core Processor CPU and a Nvidia GeForce RTX 4090 GPU.

## Retrain your own Metamizer models

If you want to retrain your own Metamizer model, run for example:

``` bash
python train.py --batch_size=10 --dataset_size=100 --n_batches_per_epoch=5000 --average_sequence_length=600 --clip_grad_value=10
```

## Citation

If this work was helpful to you, please consider citing:
```bibtex
@inproceedings{w2024metamizer,
	title={Metamizer: a versatile neural optimizer for fast and accurate physics simulations},
	author={Nils Wandel and Stefan Schulz and Reinhard Klein},
	booktitle={International Conference on Learning Representations (ICLR)},
	year={2025}
}
```

## References

The U-Net implementation is for the most part taken from https://github.com/milesial/Pytorch-UNet/ - an Open Source implementation of:  

[U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)  
*Olaf Ronneberger, Philipp Fischer, Thomas Brox*, MICCAI, 2015

For generating random initial conditions for the Burgers equation, we followed https://github.com/cics-nd/ar-pde-cnn/ - the Github repository for:  

[Physics-Constrained Auto-Regressive Convolutional Neural Networks](https://arxiv.org/abs/1906.05747)  
*Nicholas Geneva, Nicholas Zabaras*, Journal of Physics, 2020

