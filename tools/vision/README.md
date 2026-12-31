# Vision test (Qwen4)

This test finds errors and speed changes in the image input. It uses fixed images and questions with known answers.

```sh
tools/vision/gate.sh                      # encoder and server
tools/vision/gate.sh encoder              # the image encoder only
tools/vision/gate.sh server llama         # xtx and llama.cpp
python3 tools/vision/bench.py compare A.json B.json
```

The test needs approximately 23 GB of free VRAM. `encoder` takes less than 1 minute. Each server takes approximately 3 to 5 minutes.
`XTX_Q4_MODEL` gives the model file and `XTX_MMPROJ` the image encoder file (default: `mmproj-BF16.gguf`).

## What It Checks

| Part | Check | A difference is |
| --- | --- | --- |
| Encoder | The output of each image is bit-identical to `ref.json`. The language model has no effect on it. | an error (exit code 1) |
| Speed | Time to the first token for a new image, for the same request again, and for a different question about the same image. Decode speed with MTP. Medians of 5 runs. | information |
| Answers | 75 questions with one correct answer each, temperature 0 | information |

- The noise of the times between two runs of the same build is approximately 3 %, and of the decode speed 5 %.
- The questions are easy: the correct result is almost 75 of 75. They find a broken encoder or wrong positions. They do not measure small quality changes.
- If a change must change the encoder output, write the new reference with `gate.sh encoder --update`. Give the reason in the commit.
- The token counts of the image do not include the text of the request.

## Images

| File | Size | Tokens | Origin |
| --- | --- | ---: | --- |
| `icon.png` | 160 x 160 | 25 | `make_images.py` |
| `shapes.png` | 640 x 480 | 300 | `make_images.py` |
| `chart.png` | 832 x 608 | 494 | `make_images.py` |
| `lines.png` | 832 x 608 | 494 | `make_images.py` |
| `earth.jpg` | 800 x 800 | 625 | [NASA, Apollo 17](https://commons.wikimedia.org/wiki/File:The_Earth_seen_from_Apollo_17.jpg), public domain, made smaller |
| `table.png` | 1024 x 704 | 704 | `make_images.py` |
| `invoice.png` | 928 x 1216 | 972 | `make_images.py` |
| `tetons.jpg` | 2400 x 1922 | 980 | [Ansel Adams, for the US government](https://commons.wikimedia.org/wiki/File:Adams_The_Tetons_and_the_Snake_River.jpg), public domain, made smaller |
| `page.png` | 1240 x 1754 | 988 | `make_images.py` |

All names, companies and numbers in the generated images are fictional. The server makes `tetons.jpg` and `page.png` smaller, because
they are above the limit of 1024 tokens.
