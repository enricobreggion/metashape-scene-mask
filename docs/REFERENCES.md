# References

## Segmentation

- Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, and Rohit Girdhar.
  [Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527), CVPR 2022.
- [Mask2Former research repository](https://github.com/facebookresearch/Mask2Former).
- [Hugging Face checkpoint and model card](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic).
- [Transformers Mask2Former documentation, version 4.57.1](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/mask2former).
- Bolei Zhou, Hang Zhao, Xavier Puig, Sanja Fidler, Adela Barriuso and Antonio Torralba.
  [Scene Parsing through ADE20K Dataset](https://ade20k.csail.mit.edu/), CVPR 2017.
- [ADE20K dataset, publications, and terms](https://ade20k.csail.mit.edu/).

## Host application and acceleration

- [Metashape Python API 1.8.4](https://www.agisoft.com/pdf/metashape_python_api_1_8_4.pdf):
  legacy current-frame Chunk behavior and `generateMasks` without a `frames` keyword.
- [Metashape Python API 2.0.4](https://www.agisoft.com/pdf/metashape_python_api_2_0_4.pdf):
  the legacy keyword set remains present in early 2.x releases.
- [Metashape Python API 2.3.2](https://www.agisoft.com/pdf/metashape_python_api_2_3_2.pdf):
  sensor image dimensions, mask copying, and file-based `generateMasks`.
  Its 2.2.0 change log documents the addition of the `frames` argument.
- [Agisoft: working with masks](https://agisoft.freshdesk.com/support/solutions/articles/31000153479-working-with-masks).
- [PyTorch installation selector](https://pytorch.org/get-started/locally/).
- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html).

References describe the upstream components. They do not constitute an endorsement,
an accuracy evaluation of this plugin, or a replacement for the upstream license terms.
