# Narration — Mini Protein LM (11 main slides)

<!-- One "## " heading per slide, in slide order. Only the text under a heading is spoken.
     Numbers and file names are written the way they should be read aloud. -->

## Slide 1 — cover

Mini Protein LM is a small companion to this course.
It is a protein language model, small enough that you can read all of its code, train it yourself in about twenty minutes, and then run it by opening a web page.
No installation, no server, and nothing is sent anywhere.
In the next few minutes I will show you how it is built, and how each part of it points back to a notebook you have already run.

## Slide 2 — four pretrained models

Start with what the course gives you: four notebooks, and four pretrained models.
Notebook one loads the Nucleotide Transformer and DNABERT-2, to look at tokenization.
Notebook two uses ESM-2 for embeddings and attention.
Notebook three fine-tunes DNABERT on promoters.
Notebook four generates enzymes with REXzyme.
Every one of them is downloaded.
The lecture can open these models. You can look at their attention and probe their embeddings.
But the one step you cannot watch is the step that made them language models in the first place.
Pretraining happened months ago, on a cluster, on data you cannot inspect.

## Slide 3 — the app

This app fills exactly that gap.
One model, eight hundred and forty thousand parameters, trained from scratch on your own machine.
Six tabs cover the same six ideas as the course: tokens, masked prediction, embeddings, attention, classification, and generation.
The same set of weights sits behind all six, so when you change the model, every tab changes with it.
Each tab also carries three experiments to try, and tells you which slide and which notebook the topic comes from.

## Slide 4 — one class, two models

Here is the architecture, and this is the slide worth remembering.
There is one class, ninety-five lines of PyTorch: four layers, four heads, width one hundred and twenty-eight.
From that one class come two models.
The encoder may look at every residue in the sequence. It is trained to recover residues that you hide, the same recipe as BERT and ESM-2.
The decoder may only look to its left. It is trained to predict the next residue, like GPT and like REXzyme.
In the code, the difference between them is one line: the decoder adds minus infinity to the upper triangle of the attention mask.
That is all it is.
Encoder-only and decoder-only sound like different worlds in the lecture. They are one line apart.

## Slide 5 — four commands

Four commands make the whole thing.
The first downloads about sixty thousand reviewed bacterial proteins from UniProt, and removes the hundred and twenty proteins of the course dataset first, so that they stay held out.
The second trains the encoder, and then, with one extra flag, the decoder. About twenty minutes each on a laptop GPU.
The third rounds the weights to sixteen-bit floats, encodes them as text, fits the classifier head, and writes a single file of four and a half megabytes.
Then you open the HTML file.
That is the whole pipeline, and you can run it again after changing anything you like.

## Slide 6 — the forward pass in the page

Inside the page there is no framework.
The weights arrive as base sixty-four text and are decoded once into a typed array.
The forward pass — layer norm, queries times keys, softmax, times values, feed-forward — is written as plain loops in a hundred and eighty-six lines of JavaScript, which is a line-by-line port of the Python model.
You could use ONNX or transformers dot J S instead. It would be faster, and completely opaque. That would defeat the purpose.
And it is checked: nine quantities compared against PyTorch, with a worst difference of about ten to the minus five, which is only the sixteen-bit rounding.

## Slide 7 — pretraining made visible

Now, what can you actually see with it?
This is the similarity between the twenty amino acid vectors that the model looks up. On the left, before training. On the right, after.
The letters are ordered by chemical group, and the orange boxes mark the same six groups in both pictures.
Before training, there is nothing.
After twenty minutes: isoleucine, leucine and valine sit together. Phenylalanine, tyrosine and tryptophan sit together. Aspartate and glutamate sit together.
Put a number on it. The mean similarity inside a chemical group goes from zero to plus zero point one one, while across groups it stays near zero.
Nobody gave this model a chemistry table. It only ever saw which residues occur in which contexts.

## Slide 8 — what scale buys

The second thing you can see is what scale buys.
Same task, cytoplasm or membrane. Same linear head on top. Same hundred and twenty test proteins. Only the representation changes.
Amino acid composition alone gets eighty percent.
The same mini encoder with random weights gets eighty-six, so some of that is the architecture rather than the training.
Pretrained, ninety.
ESM-2, nine times larger, ninety-seven and a half.
Read it downwards and you have the argument for pretraining, and for scale, in one picture.
Then read the orange line. A hundred and twenty proteins means one protein is nearly a point, and relatives of these proteins sit in the training data of every row, including ESM-2.

## Slide 9 — steering the generator

The third thing is steering.
The decoder was trained with a control tag at the front, either cytoplasm or membrane. That is the same idea as the reaction prompt of REXzyme in notebook four.
Twenty sequences per setting, scored by the classifier from the previous tab, which never saw the generator.
With the membrane tag, sixteen out of twenty come back called membrane.
With no tag, five.
With the cytoplasm tag, none at all.
One token at the front. Nothing else changed.

## Slide 10 — the limits

And the limits, which are on the slide and not in a footnote.
This is not a research model: the smallest ESM-2 is ten times larger and saw about a thousand times more sequences.
This is not an unseen test: homologues of the test proteins are in everybody's training data.
These are not designed proteins: the generated sequences are untested samples, and notebook four lists the checks that a real design has to pass.
Every one of those sentences is also printed in the app itself, on the tab it applies to.
For real work, use the models of the course.
Being small is the feature here. Being right is not the claim.

## Slide 11 — where it lives

It lives in one folder, called mini L L M, next to the notebooks.
Four commands rebuild it, and then you open index dot html.
Every number in these slides was computed from the files in that folder by a script, rather than typed in, so if you retrain the model the slides change with it.
Open it, break it, retrain it.
