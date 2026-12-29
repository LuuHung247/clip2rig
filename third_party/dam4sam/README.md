# DAM4SAM vendored source

Source: https://github.com/jovanavidenovic/DAM4SAM, revision
`aad389b85c224bd408da8923e8fcb96410cf7e30`, Apache-2.0 (see LICENSE).

Only the upstream sam2 Python package and its tracker are included. The package
was renamed to `dam4sam_sam2`, including Hydra targets and search paths. The
tracker accepts explicit checkpoint, config, and device arguments, reports the
predicted IoU, and uses NumPy/OpenCV equivalents of VOT region operations.
A propagation return-variable error was corrected. Global random seeding and the upstream prebuilt CUDA extension were removed.
The extension remains optional; SAM's Python fallback handles its absence.
References containing `sam2.1` are upstream model identifiers, checkpoint
filenames, and config paths, not imports of the installed package.
