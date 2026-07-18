import tyro

from so100_hackathon.apis.relative_leader_guide import Config, main

if __name__ == "__main__":
    main(tyro.cli(Config))
