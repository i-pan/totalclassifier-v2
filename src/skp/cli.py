"""Configure storage before importing training or analysis dependencies."""

from skp.bootstrap import configure_storage_environment


def train():
    from skp.initialize import verify_inventory

    verify_inventory(required=False)
    configure_storage_environment()
    from skp.train import main

    main()


def curves():
    from skp.initialize import verify_inventory

    verify_inventory(required=False)
    from skp.paths import load_project_dotenv

    load_project_dotenv()
    from skp.curves import main

    main()
