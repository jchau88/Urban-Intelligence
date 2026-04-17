import argparse
from train import train_model
from test import test_model


def main():
    parser = argparse.ArgumentParser(
        description="Taxi Driver Classification — CS586 Project 2"
    )
    parser.add_argument("mode", choices=["train", "test"],
                        help="Choose 'train' or 'test'")
    parser.add_argument("--test_dir", default="./test_data",
                        help="Path to the folder containing test CSV files")
    args = parser.parse_args()

    if args.mode == "train":
        print("Starting training process...")
        train_model()
    elif args.mode == "test":
        print("Starting testing process...")
        test_model(args.test_dir)
    else:
        print("Invalid mode. Choose 'train' or 'test'.")


if __name__ == '__main__':
    main()
