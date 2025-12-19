from src.constants.vocabulary import STOI


def encode(string):
    return [STOI[c] for c in string]
