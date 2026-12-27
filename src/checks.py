"""Direction, correctness and citation checks. No external dependencies."""
from dataclasses import dataclass

SWAP = {"a_to_b": "b_to_a", "b_to_a": "a_to_b",
        "bidirectional": "bidirectional", "n/a": "n/a"}


@dataclass(frozen=True)
class Answer:
    family: str
    subtype: str
    direction: str

    def swapped(self):
        return Answer(self.family, self.subtype, SWAP[self.direction])


def order_checks(ab, ba, reference):
    """Inputs are committed answers. None marks an abstention or missing answer."""
    eligible = ab is not None and ba is not None and ab.family == ba.family == reference.family
    result = {"exact_ab": ab == reference, "eligible": eligible,
              "agreement": None, "direction_correct_twice": None}
    if eligible:
        aligned = ba.swapped().direction
        result.update(agreement=ab.direction == aligned,
                      direction_correct_twice=ab.direction == aligned == reference.direction)
    return result


def complete_coverage(citations, evidence):
    """Pass only eligible mechanism steps, one iterable of cited IDs per step."""
    hits = [bool(set(ids).intersection(evidence)) for ids in citations]
    return bool(hits) and all(hits)


def demo():
    reference = Answer("metabolism", "slower breakdown", "a_to_b")
    for label, predicted in [("Matches reference", reference),
                             ("Consistent error", reference.swapped())]:
        print(label, order_checks(predicted, predicted.swapped(), reference))
    print("Citation coverage", complete_coverage([["record-A"], ["record-B"]],
                                                  {"record-A", "record-B"}))


if __name__ == "__main__":
    demo()
