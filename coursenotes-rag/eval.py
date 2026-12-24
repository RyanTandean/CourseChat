"""Does search find the right page? Compares meaning, keywords and both together.

    python eval.py "course name"

Runs the app's own search on a course that holds Enumeration-1.pdf, with no model calls.
A question passes if one of the 6 passages found is on a page that answers it.

The questions were drafted by a model reading the notes, so they share some of its wording,
which flatters keyword search. Choose settings with TUNING only, and report HELD_BACK.
"""
import sys

from rag.retriever import PGVector, CONNECTION_STRING, embeddings, search
from rag.study import store

COUNT = 6  # as in chat

TUNING = [
    ('Theorem 2.17', {55}),
    ('What is a prefix decomposition?', {80}),
    ('Definition 3.2', {71}),
    ('What is a well-formed parenthesization?', {110}),
    ('How does the Partial Fractions Theorem work?', {98, 99}),
    ('What is a polyexp function?', {106, 107}),
    ('What is the Main Theorem in the recurrence chapter?', {102}),
    ('What is a flush in poker?', {33, 34}),
    ('What are mutually inverse bijections?', {21, 22}),
    ('What is an indicator vector?', {22}),
    ('What is a homogeneous linear recurrence relation?', {93, 94}),
    ('How do I count selections where the same type of item can be picked more than once?', {19, 20}),
    ('What is the chance that nobody gets their own coat back?', {35, 36, 37}),
    ('How do I count bit strings that avoid a given substring?', {81, 82, 83, 84}),
    ('How do I take the square root of a power series?', {107, 108, 109}),
]
HELD_BACK = [
    ('What does the Sum Lemma say?', {51}),
    ('State the Product Lemma', {51, 52}),
    ('When can I use the String Lemma?', {53}),
    ('What is the Vandermonde convolution formula?', {27, 28}),
    ("What is Pascal's Triangle?", {18, 19}),
    ('What is a derangement?', {35, 36}),
    ('Explain the Inclusion/Exclusion formula', {25, 62, 63}),
    ('What is a block decomposition?', {76, 77}),
    ('What does unambiguous mean for a regular expression?', {74}),
    ('What are the Catalan numbers?', {109, 110, 111}),
    ('Theorem 4.8', {95}),
    ('When should I multiply and when should I add the number of choices?', {12, 13}),
    ('How many ways can you order the elements of a set?', {14, 15}),
    ("How many ways are there to pick k things out of n when order doesn't matter?", {16, 17}),
    ('How do I show two sets have the same number of elements without counting them?', {20, 21}),
    ('What are the odds that two people in a group are born on the same day?', {28, 29, 30}),
    ('What prior math courses do I need for this class?', {6}),
    ('How do I expand a power of one plus x?', {45}),
    ('How do I turn a set of objects with sizes into a power series?', {49}),
    ('How many ways can I write n as an ordered sum of positive integers?', {54, 55}),
    ('How many subsets have no two consecutive numbers?', {59, 60, 61}),
    ('How do I get the generating series from a regular expression?', {75, 76}),
    ('Closed formula for the Fibonacci numbers', {91, 93}),
    ('How do I solve a recurrence that has an extra non-zero term on the right?', {104, 105}),
    ('Why do we assume all outcomes are equally likely?', {26}),
]


def main(course: str) -> None:
    db = PGVector(connection=CONNECTION_STRING, embeddings=embeddings, collection_name=course)
    methods = {
        "meaning": lambda q: [d.metadata["page"] for d in db.similarity_search(q, k=COUNT)],
        "keywords": lambda q: [r["cmetadata"]["page"] for r in store.keyword_search(course, q, COUNT)],
        "hybrid": lambda q: [d.metadata["page"] for d in search(course, q, COUNT, db)],
    }
    for title, questions in (("Tuning", TUNING), ("Held back", HELD_BACK)):
        print(f"\n{title}")
        for name, find in methods.items():
            missed = [q for q, pages in questions if not pages & {int(p) for p in find(q)}]
            print(f"  {name:9} {len(questions) - len(missed)} of {len(questions)}")
        print("  missed by hybrid:", *missed or ["none"], sep="\n    ")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
