import pathlib
import resvg_py

def main():
    folder=pathlib.Path("assets/pieces")
    for source in sorted(folder.glob("*.svg")):
        png=resvg_py.svg_to_bytes(svg_path=str(source),width=256,height=256,skip_system_fonts=True,shape_rendering="geometric_precision")
        source.with_suffix(".png").write_bytes(png)

if __name__=="__main__":
    main()
