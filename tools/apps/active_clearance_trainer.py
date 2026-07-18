import tyro

from so100_hackathon.apis.active_clearance_trainer import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
