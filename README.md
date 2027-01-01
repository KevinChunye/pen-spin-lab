# Pen-spin lab

Run Jiayi Weng's [365-byte pen-spinning policy](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree) with one command, and read it in plain Python.

![A simulated robot hand catches a falling pen and keeps spinning it](demo.gif)

```sh
./run.sh                       # 128 drops, original 365-byte policy
./run.sh readable.py           # the same test with the readable version
./run.sh --view --trials 1     # watch one drop in a 3D window
```

No dataset, GPU, robot or Git LFS is needed. The first run downloads two public repos and builds the scene.

## How the policy works

Think of a flip-book with 8 pages. Each page is one hand pose: 22 joint angles. The program looks at the falling pen once, picks the page to open first, and then flips a page every 120 ms. It never looks at the pen again. See [`readable.py`](readable.py).

## What is in here

| File | What it does |
| --- | --- |
| `run.sh` | Sets everything up and runs the author's own test script, unmodified |
| `readable.py` | The policy with named joints and comments |
| `rebuild_scene.py` | Builds the simulated hand and pen from Unitree's public files |

## Does the rebuilt scene match the author's?

- On the author's default 128 drops, the 365-byte policy passes 114 (89.1%). He reports 913 of 1,024 (89.2%) on other drops.
- On the first 128 drops he published one by one, the result is the same on 125. The scene passes 109 and his passes 108.
- `readable.py` gives the same output as the original on 20,000 random inputs.

Everything here is simulation. Nothing has been tested on a real hand.

## Credits

The policy and test are by [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets). The hand and pen come from [Unitree](https://github.com/unitreerobotics/unitree_dex5s_pen_spin) (BSD 3-Clause). The author's repo has no overall licence, so ask him before making this repo public.
