# Auditing the GVLiD Grapevine Leaf Disease Dataset

## Overview

This repository contains the code and supporting materials for the research study *Auditing the GVLiD Grapevine Leaf Disease Dataset: Duplicate Images, Conflicting Labels and Unreliable Metadata*.

The study investigates the reliability of the GVLiD (GrapeVine Leaf identification of the Diseases) dataset, Version 5, which contains 3,477 image files across four classes:

- Black Rot
- Esca
- Leaf Blight
- Healthy

The audit examines potential problems in the dataset, including label disagreements, duplicate photographs, cross-class duplicates, and inconsistencies in metadata fields such as vineyard ID, GPS coordinates, lighting, and weather.

## Research Objectives

The project addresses four main research questions:

1. Are the disease labels in the metadata file consistent with the class folders?
2. Is every file a distinct photograph?
3. Do the vineyard, GPS, lighting, and weather fields describe the photographed scene?
4. How much do the findings from the dataset audit affect benchmark results?

## Dataset

The study uses GVLiD Version 5, originally introduced as a grapevine leaf disease image dataset collected in Maharashtra, India.

The dataset contains four disease/health categories and associated metadata.

**Note:** The original dataset is not redistributed in this repository. Users should obtain it from its original source and follow the applicable access and usage conditions.

## Main Components

This repository is intended to contain the scripts and materials used for:

- Dataset inspection and label consistency analysis.
- Duplicate image detection and grouping.
- Identification of cross-class duplicate groups.
- Metadata consistency analysis.
- Dataset cleaning and preparation.
- Image classification experiments.
- Image-level and vineyard-ID-blocked cross-validation.
- Statistical analysis and result visualisation.

## Experimental Evaluation

The study evaluates image classification using frozen pretrained convolutional neural network backbones.

The models considered include:

- ConvNeXtTiny
- EfficientNetB0
- MobileNetV2

Performance is assessed using accuracy and macro-F1 score. The experiments also examine the effects of dataset cleaning and evaluation split strategies.


## Requirements

The code is intended to run using Python. The required packages and their versions should be listed in `requirements.txt`.

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## Reproducibility

To reproduce the experiments:

1. Obtain the GVLiD Version 5 dataset from its original source.
2. Arrange the dataset according to the expected directory structure.
3. Install the required Python dependencies.
4. Run the relevant analysis and evaluation scripts.
5. Refer to the research paper for the experimental methodology and interpretation of results.

Exact commands and dataset paths will be added once the scripts are organised and uploaded.

## Important Limitations

- Folder labels were used as the reference labels but were not independently verified by an expert in this audit.
- The preliminary rater check does not establish which label source is correct.
- Perceptual-hash-based duplicate grouping is a heuristic.
- The cleaned benchmark excludes cross-class duplicate groups.
- The reported classification results should be interpreted in light of the dataset limitations and evaluation design.

## Citation

If you use this repository in your research, please cite the associated research paper:

**Paper title:** *Auditing the GVLiD Grapevine Leaf Disease Dataset: Duplicate Images, Conflicting Labels and Unreliable Metadata*

Full bibliographic details will be added after publication.

## License

A license for this repository will be specified by the authors. Please check the repository for applicable terms before reusing its code.

## Acknowledgements

We acknowledge the authors of the original GVLiD dataset for making the grapevine leaf disease image collection available for research.
