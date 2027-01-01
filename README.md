# Wildfire detection with a CNN

A small convolutional neural network that looks at a photo of a forest and decides if it shows a wildfire. It reached **76.6% accuracy** on test photos it had not seen. I built it with TensorFlow during my AICTE internship.

![Forest photos with fire or smoke](docs/fire-samples.png)
![Forest photos without fire](docs/no-fire-samples.png)

*Photos from the dataset. Many fires show only smoke, and fog or an orange sunset can look similar.*

## How it works

```mermaid
flowchart LR
    I[Photo, resized to<br/>150 × 150] --> C1[Conv 32<br/>+ pooling]
    C1 --> C2[Conv 64<br/>+ pooling]
    C2 --> C3[Conv 128<br/>+ pooling]
    C3 --> D[Dense 512<br/>+ dropout 0.5]
    D --> S[Sigmoid]
    S --> R[fire or no fire]
```

The three convolution layers find edges, then textures, then larger shapes. The dense layer combines them, and the last layer gives one number between 0 and 1: near 0 means fire and near 1 means no fire. Dropout switches off half of the dense layer at random during training, which reduces overfitting. The network has 19 million parameters, almost all of them in the dense layer.

## Result

| Photos | Count | Accuracy |
| --- | ---: | ---: |
| Training | 1,887 | |
| Validation | 402 | 74.2% |
| Test | 410 | 76.6% |

The scores use full batches of 32 only, so 384 photos of each set.

![Accuracy by epoch](docs/accuracy.png)

Validation accuracy stops improving after about five epochs.

## Run it

Open [`wildfire_detection.ipynb`](wildfire_detection.ipynb) in [Kaggle](https://www.kaggle.com/code) or Google Colab and run the cells in order. The first cell downloads the dataset. In Colab, change the three dataset folders in the fourth cell to the path that the first cell prints, and in the last three cells. Training took about 80 minutes without a GPU.

## Limits

- It is not accurate enough for a real warning system. About one photo in four is wrong.
- Only accuracy was measured. For fires, recall matters more, because a missed fire is worse than a false alarm.
- Every second epoch trained on a single batch, because the data generator ran out of images. The 12 epochs are really about 6 full ones, and the training line in the chart jumps for the same reason.
- The model sees no changed copies of the photos. Flips, rotations and a pretrained network such as MobileNet are the next things to try.

## Internship notes

| Week | Work |
| --- | --- |
| 1 | [Deep learning concepts and project plan](notes/week-1-deep-learning-concepts.pdf) |
| 2 | [Data loading and first model](notes/week-2-data-and-model.ipynb) |
| 3 | [Training, testing and prediction](wildfire_detection.ipynb) |

## Credits and licence

The photos come from [The Wildfire Dataset](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset) by El-Madafri, Peña and Olmedo-Torre, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample images here are resized copies. The code is under the [MIT licence](LICENSE).
