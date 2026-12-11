# Course template

This repository contains the material of the [https://www.sib.swiss/training/course/20261211_BLLMS](https://www.sib.swiss/training/course/BLLMS) course of the SIB.

## pre-requisites

This course is designed for PhD students, postdoctoral and other researchers in the life sciences, from both academia and industry, who already have practical experience with deep learning and would like to use pre-trained biological language models in their own analyses.


In order to follow this course you will need to have access to a GPU, with enabled CUDA bindings and libraries.

You can do so either either by installing them on your own computer or by using either [google colab](https://colab.research.google.com/) (tesla T4 GPUs available most of the time) or [kaggle](https://www.kaggle.com/) (T4 GPUs available 30h/week)

> NB: for the last two options you will have to create an account with the specified provider.

## slides

The lecture slides live in [`slides/`](slides/): each deck is a [Marp](https://marp.app/) markdown file (`NN_topic.md`, with `NN_topic_notes.md` presenter notes), and a compiled `.html` version of each deck is committed next to it — the HTML files can be opened directly in a browser and presented with <kbd>P</kbd> (presenter view: press <kbd>Alt</kbd>+<kbd>P</kbd>).

To re-compile a deck after editing its markdown, run from the repository root (the relative image paths only resolve from there):

```bash
# if marp-cli is installed:
marp slides/01_intro_landscape.md -o slides/01_intro_landscape.html

# otherwise, without installing anything:
npx --yes @marp-team/marp-cli slides/01_intro_landscape.md -o slides/01_intro_landscape.html
```

Please re-compile and commit the `.html` together with any change to a deck.
The full plan for the decks (topics, schedule, sources) is in [`slides/slide_plan.md`](slides/slide_plan.md).

## after the course: a small model to open up

[`mini_llm/`](mini_llm/) holds a protein language model small enough to read, retrain and run in a browser. Open [`mini_llm/app/index.html`](mini_llm/app/index.html) to revise tokenization, masked prediction, embeddings, attention, classification and generation on one model, without installing anything. It is a teaching model, not an analysis tool; see its [README](mini_llm/README.md).

---

Any contribution to this course material is highly appreciated 👍. 
Please [create an issue](https://github.com/sib-swiss/bio-llm-training/issues) or submit a pull request to do so.
