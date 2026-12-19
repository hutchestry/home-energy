# python -m homeenergy            open the local web page (settings, progress, dashboard)
# python -m homeenergy update     download and rebuild without the page (for a daily schedule);
#                                 needs the password saved in the keychain
import sys

from . import pipeline, server


def main():
    if sys.argv[1:] == ["update"]:
        settings = pipeline.load_settings()
        if settings is None:
            raise SystemExit("no settings yet: run `python -m homeenergy` once and fill in the form")
        pipeline.run(settings)
    elif sys.argv[1:] in ([], ["--no-browser"]):
        server.serve(open_browser="--no-browser" not in sys.argv)
    else:
        raise SystemExit("usage: python -m homeenergy [update | --no-browser]")


if __name__ == "__main__":
    main()
