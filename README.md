# dora-openarm-data-collection-ui

A [dora-rs](https://dora-rs.ai/) node that provides UI for data collection with OpenArm.

## Reference videos

Videos of the task done right are shown under the task, muted and looping.
Set `--reference-video-dir` (`REFERENCE_VIDEO_DIR`) to where they are. A
task's videos are:

- `reference_video` of the task: a URL, played as is (no directory
  needed), or a file name in the directory,
- or else every video (`.mp4`, `.m4v`, `.webm`, `.mov`) in
  `<directory>/<task set>/<task number from 1>/`, in name order. The task
  set is the metadata's `task_set`, or the metadata file's name.

A file that `reference_video` names but isn't found is shown as a note, so
recording still works without it.

## Languages

The UI is shown in the language that the Web browser prefers. English is
used for languages that the UI doesn't have. Use the menu at the left end of
the action bar at the top or add `?lang=<language>` such as `?lang=ja` to
the URL to use another language.

The UI's text is in `src/dora_openarm_data_collection_ui/locales/`, one YAML
file per language. To add a language, add `<language>.yaml` such as
`ja.yaml` or `zh-TW.yaml` with `language_name`, the language's name in
itself. `en.yaml` has all text. Text that isn't in a language is taken from
its parent language such as `zh.yaml` for `zh-TW.yaml` and then `en.yaml`.

Tasks in the metadata may have `prompt_<language>` such as `prompt_ja`. It's
shown instead of `prompt` in that language. Its parent language is also used
such as `prompt_zh` for `zh-TW`. The recorder still uses `prompt`.

## Task details

A task may also have these fields, shown under its prompt in this order.
Each one may have `<field>_<language>` such as `setup_ja`, used like
`prompt_<language>`. Line breaks are kept, so write long text with `|-`.

| Field | Shown as |
|---|---|
| `description` | Plain text |
| `caution` | "Caution", highlighted |
| `skip` | "Skip when", highlighted |
| `setup` | "Preparation" |
| `done` | "Done when" |
| `reset` | "Before the next round", small |

```yaml
tasks:
  - prompt: Put the cup on the plate
    setup: Put the cup on the left side of the table.
    done: The cup is on the plate.
    caution: |-
      Don't hit the plate.
      Hold the cup by its handle.
    setup_ja: カップをテーブルの左側に置く。
```

## Cell lifter

When the robot is an OpenArm Cell (the metadata's `equipment.embodiments` has
`lifter`), the key bar shows the lifter's height from `elevation_observation`
(dora-openarm-cell-lifter's height in mm). Under a KER leader it also shows
▲ Up / ▼ Down buttons, which move the lifter through `lifter_command` only
while held, and not while recording. A VR leader moves the lifter with its
stick instead. A held move is stopped if the page stops repeating it for
0.6 s, such as when the browser closes mid-press.
With the live camera view, the lifter sits at the right end of the camera
tabs instead of in the key bar.

## Errors

The errors panel below the task shows:

- errors from dora,
- nodes in the dataflow that failed,
- errors sent to `POST /api/errors` with a JSON object such as
  `{"source": "recorder", "message": "Disk full"}`. It's for other
  programs such as one that watches the dataflow.

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"source": "recorder", "message": "Disk full"}' \
  http://127.0.0.1:8000/api/errors
```

The same error again counts up instead of adding a new one. "Clear errors"
in the panel clears them.

## Live camera view

The right side shows the cameras live, below the keys. Its tabs pick
the head camera, the head with both wrists, or all cameras. Only the
picked cameras are sent, at `--camera-view-fps` frames per second
(`CAMERA_VIEW_FPS`, 10 by default; 0 turns the view off).

A camera shows up once it has sent a frame, and shows "No signal" when
it has sent nothing for 2 seconds. A tab with such a camera shows ⚠.
Only JPEG frames are shown.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
