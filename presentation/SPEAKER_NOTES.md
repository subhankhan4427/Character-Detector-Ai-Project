# InkLens presentation notes

Nine slides plus live demo should fit a 10-minute presentation. Aim for about one minute per slide and one minute for the demo. Both members should rehearse every slide and the code path.

1. **Title:** Introduce the two authors and the limited task: one character per image.
2. **Problem:** Explain handwriting variation. Do not claim the system reads whole words.
3. **Data:** Explain EMNIST Balanced, the official test split, and why validation was carved from training only.
4. **Architecture:** Walk through browser image, ink crop, resizing, CNN, and the conditional output. Explain that Digits only and Letters only restrict the possible classes when the user already knows the type.
5. **Models:** Explain why flattened-pixel logistic regression is a fair simple baseline and why convolution can learn local stroke shapes.
6. **Results:** State 86.36% versus 64.55% test accuracy. Explain macro F1 briefly.
7. **Comparison:** Same CNN and epochs, 25% versus 100% of training data, measured on validation. Avoid claiming causation beyond this controlled experiment.
8. **Failures:** Show confusing letter pairs and state the test images differ from mouse drawings.
9. **Demo:** Run `python app.py` beforehand. Draw an A or upload `samples/A.png`. For a handwritten 8, choose Digits only to avoid confusion with B. Show the processed preview and the other guesses control. If the live app fails, show the saved figures and explain the pipeline.

## Likely questions

- **Why is this AI?** The CNN learns parameters from labeled images rather than matching fixed templates.
- **What exactly is the input?** One isolated character, converted to a 28 × 28 grayscale image.
- **Why 47 classes, not 62?** EMNIST Balanced merges some visually similar upper/lower case classes. It balances the benchmark and makes training manageable.
- **Why use a CNN?** Convolutions learn local visual patterns such as curves and intersections from two-dimensional pixels.
- **How was data leakage avoided?** Validation came from the official training split. The official test split was held out until final evaluation.
- **What is the baseline?** A linear logistic classifier trained on the same normalized images flattened to 784 values.
- **What does the 25% comparison prove?** For this architecture and four-epoch budget, more fitting data improved validation accuracy. It does not prove that more data always helps.
- **Can it read a word?** No. Word reading needs character segmentation or a sequence model and a separate word-level dataset.
- **Why might a drawn character fail?** Canvas strokes and cropping differ from the scanned handwriting in EMNIST.
- **How do you reproduce it?** Install `requirements.txt`; run `train.py`, `evaluate.py`, and `ablation.py`; start `app.py`. The submitted ZIP already includes trained models for the demo.
