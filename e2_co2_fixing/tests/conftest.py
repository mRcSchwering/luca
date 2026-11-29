import logging

from tests.config import DEBUG

logging.basicConfig(level=logging.DEBUG if DEBUG else logging.INFO)
