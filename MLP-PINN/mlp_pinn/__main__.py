"""Import original MLP weights or export two frozen parameters."""
import argparse
from pathlib import Path

from .data import read_table
from .inversion import export_parameters, file_sha256, import_original_checkpoint, load_inverse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    convert = sub.add_parser("import-checkpoint")
    convert.add_argument("--source", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    export = sub.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--table", type=Path, required=True)
    export.add_argument("--id-column", default="sample_id")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--device", default="auto")
    export.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.command == "import-checkpoint":
        print(import_original_checkpoint(args.source, args.output))
    else:
        model, prep, provenance = load_inverse(args.checkpoint, args.device)
        table = read_table(args.table, args.id_column)
        print(export_parameters(model, prep, provenance, table, args.output,
                                id_column=args.id_column, batch_size=args.batch_size,
                                checkpoint_sha256=file_sha256(args.checkpoint)))


if __name__ == "__main__":
    main()
