from src.constants.vocabulary import ITOS


def decode(list):
    return "".join([ITOS[i] for i in list])
