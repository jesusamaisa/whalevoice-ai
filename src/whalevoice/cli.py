"""Command line interface."""

from collections import Counter
from typing import Annotated

import typer

from whalevoice import config

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def choose() -> None:
    """Draw the clip list from the published annotations (the result is in the repository)."""
    from whalevoice.catalogue import choose_clips, read_annotations, write_clips
    from whalevoice.download import audio_url, fetch, list_recordings

    table = config.RAW / "annotations.csv"
    if not table.exists():
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_bytes(fetch(audio_url("Annotations.csv")))
    clips = choose_clips(read_annotations(table), list_recordings())
    write_clips(clips, config.CLIP_LIST)
    typer.echo(f"{len(clips)} clips: {dict(Counter(c.label for c in clips))}")


@app.command()
def download(
    drop_failed: Annotated[
        bool, typer.Option(help="Remove clips that cannot be read from the list.")
    ] = False,
) -> None:
    """Fetch the clips of the list; run it again to continue after an interruption."""
    from whalevoice.catalogue import read_clips, write_clips
    from whalevoice.download import download_clips

    clips = read_clips(config.CLIP_LIST)
    problems = download_clips(clips, config.CLIPS)
    for problem in problems.values():
        typer.echo(problem, err=True)
    if drop_failed:
        write_clips([c for c in clips if c.id not in problems], config.CLIP_LIST)
    typer.echo(f"{len(clips) - len(problems)} of {len(clips)} clips are here")


@app.command()
def samples() -> None:
    """Cut the examples of the demo page out of the test recordings."""
    from whalevoice.samples import make_samples

    make_samples()


@app.command()
def marks() -> None:
    """Check whether the published marks lie on the sounds."""
    from whalevoice.experiments import alignment_report

    alignment_report()


@app.command()
def validate() -> None:
    """Compare all models and splits on the development hydrophones."""
    from whalevoice.experiments import validation_report

    validation_report()


@app.command()
def test() -> None:
    """Final numbers on the hydrophones that no model was trained or chosen on."""
    from whalevoice.experiments import test_report

    test_report()


@app.command()
def export(
    sure: Annotated[float, typer.Option(help="Least probability for a definite answer.")] = 0.7,
) -> None:
    """Train, calibrate and export the model of the service, then check the file."""
    from whalevoice.serving import serving_report

    serving_report(sure)


@app.command()
def figures() -> None:
    """Draw the figures of the README from the reports."""
    from whalevoice.figures import draw_all

    draw_all()


if __name__ == "__main__":
    app()
