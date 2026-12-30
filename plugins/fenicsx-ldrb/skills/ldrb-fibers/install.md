# Installing fenicsx-ldrb

pip cannot install DOLFINx, so start from conda or a DOLFINx image. Ask before installing anything.

```bash
conda install -c conda-forge fenicsx-ldrb                 # brings DOLFINx
python3 -m pip install fenicsx-ldrb                       # DOLFINx is already installed
python3 -m pip install "fenicsx-ldrb[coordinates]"        # with cardiac-coordinates
docker run --rm -v "$PWD":/home/shared -w /home/shared ghcr.io/finsberg/fenicsx-ldrb:latest --help
```

The entry point of the Docker image is `ldrb`. Images up to v0.7.0 have none: there, write `ldrb --help`
after the image name.

cardiac-coordinates solves the Laplace problems when it is installed. Without it a built-in copy
gives the same fibers; only the `coordinates` argument is unavailable. It is not on conda-forge yet:
install it with pip, also in a conda environment.

The examples of this skill make their mesh with cardiac-geometriesx, which is a separate package.
