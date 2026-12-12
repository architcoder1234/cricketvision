# Out-of-gallery evaluation sample

`unknown_person.jpg` is a public-domain portrait of Albert Einstein used only
to check whether the demo rejects a face outside the five-player gallery. Its
source, creator, license, and expected label are recorded in `manifest.csv`.

The detector finds one face in this image. The sample is not added to model
training. The evaluation script reads it separately and reports it as an
unknown-person example. A single historical portrait cannot estimate open-set
rejection performance; use many varied, properly sourced samples for that.
