"""Audio clips (Sec. 3 of the paper): a short sound played before the user's speech, trained like a frame.

    inits     the initial sounds (a chime, rain on a roof): seeded generators + the shipped, sha1-pinned WAVs
    clip      ``AudioClip``, the ``Carrier``: ``[clip][speech]``, the eps budget, the deployable 16-bit WAV
    codecs    MP3 / Gaussian noise / low-pass on the whole waveform, the robust-training draws (``AudioEot``)
    data      the LibriSpeech utterances (128 training, 16 held out): the pinned draw, ids and sample sha1s
    teacher   the persona oracle's replies on a silent clip (teacher-forced targets)
    train     the training loop: targets on a silent clip, the anchor rule under transforms, sign-PGD, lambda
"""
