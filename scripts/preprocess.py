from kberec.data import build_arg_parser, preprocess_interactions


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    preprocess_interactions(
        input_csv=args.input_csv,
        output_path=args.output_path,
        user_col=args.user_col,
        item_col=args.item_col,
        time_col=args.time_col,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        max_len=args.max_len,
    )
