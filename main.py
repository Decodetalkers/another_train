from typing import Tuple, List
import matplotlib.pyplot as plt
import torch
import torchaudio
import torchaudio.functional as F
import typing
from torch import Tensor

waveform, sample_rate = torchaudio.load("./misc/voice.wav")

print(waveform.size())


bundle = torchaudio.pipelines.MMS_FA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = bundle.get_model(with_star=False).to(device)

TRANSCRIPT = "this is a text for me to recording my voice".split()

with torch.inference_mode():
    emission, _ = model(waveform.to(device))

assert type(emission) is torch.Tensor

print(emission.size())


LABELS = bundle.get_labels(star=None)

DICTIONARY = bundle.get_dict(star=None)
tokenized_transcript = [DICTIONARY[c] for word in TRANSCRIPT for c in word]

for t in tokenized_transcript:
    print(t, end=" ")
print()


def align(emission: Tensor, tokens: List[int]) -> Tuple[Tensor, Tensor]:
    targets = torch.tensor([tokens], dtype=torch.int32, device=device)
    alignments, scores = F.forced_align(emission, targets, blank=0)

    alignments, scores = (
        alignments[0],
        scores[0],
    )  # remove batch dimension for simplicity
    assert type(scores) is Tensor
    scores = scores.exp()  # convert back to probability
    return alignments, scores


aligned_tokens, alignment_scores = align(emission, tokenized_transcript)

token_spans = F.merge_tokens(aligned_tokens, alignment_scores)

print("Token\tTime\tScore")
for s in token_spans:
    print(f"{LABELS[s.token]}\t[{s.start:3d}, {s.end:3d})\t{s.score:.2f}")


def unflatten[T](list_: List[T], lengths: List[int]) -> List[List[T]]:
    assert len(list_) == sum(lengths)
    i = 0
    ret: List[List[T]] = []
    for l in lengths:
        ret.append(list_[i : i + l])
        i += l
    return ret


word_spans = unflatten(token_spans, [len(word) for word in TRANSCRIPT])


# Compute average score weighted by the span length
def _score(spans: List[F.TokenSpan]) -> int | float:
    return sum(s.score * len(s) for s in spans) / sum(len(s) for s in spans)


def preview_word(
    waveform: torch.Tensor,
    spans: List[F.TokenSpan],
    num_frames: int,
    transcript: str,
    sample_rate=bundle.sample_rate,
) -> Tensor:
    ratio = waveform.size(1) / num_frames
    x0 = int(ratio * spans[0].start)
    x1 = int(ratio * spans[-1].end)
    print(
        f"{transcript} ({_score(spans):.2f}): {x0 / sample_rate:.3f} - {x1 / sample_rate:.3f} sec"
    )
    segment = waveform[:, x0:x1]
    return segment


num_frames = emission.size(1)

preview_word(waveform, word_spans[2], num_frames, TRANSCRIPT[2], sample_rate)
