# Third-party notices

The MIT license in this repository covers this plugin's own source and documentation.
No third-party source files, datasets, model weights, Metashape binaries, or installed
Python environments are included in its release archives.
The class IDs and names in `scene_mask/labels.json` and the [test fixture](tests/fixtures/README.md)
come from the [pinned model configuration](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic/blob/aa25c92404a40599614215e76514c79b427c7527/config.json).
They contain no pixel annotations.

## Model and dataset

- Checkpoint: [facebook/mask2former-swin-large-ade-semantic](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic).
- Pinned revision: `aa25c92404a40599614215e76514c79b427c7527`.
- The Hugging Face model card declares its license as **other**. Do not infer the
  checkpoint's redistribution or commercial-use rights from this plugin's MIT license.
- The [Mask2Former research source](https://github.com/facebookresearch/Mask2Former)
  (© 2022 Meta, Inc.) has its own [MIT license](https://github.com/facebookresearch/Mask2Former/blob/main/LICENSE).
  Its code license is not treated here as a replacement for checkpoint or dataset terms.
- ADE20K has separate [dataset terms](https://ade20k.csail.mit.edu/). No training images
  or annotations are redistributed. Review the actual upstream terms for the intended use.

## Runtime dependencies

Dependencies are installed from their upstream distributions and retain their own licenses:

| Component | Upstream |
|---|---|
| PyTorch | https://github.com/pytorch/pytorch |
| Transformers | https://github.com/huggingface/transformers |
| NumPy | https://github.com/numpy/numpy |
| Pillow | https://github.com/python-pillow/Pillow |
| SciPy | https://github.com/scipy/scipy |

The GUI uses the PySide binding supplied with Metashape. This project does not package
Qt, PySide, or Metashape. Users need an appropriately licensed Metashape Professional
installation. Agisoft, Metashape, Meta, Hugging Face, and other product names belong to
their respective owners.
