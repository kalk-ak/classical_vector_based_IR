import itertools
import math
from optparse import Option
from os import device_encoding
import re
from collections import Counter, defaultdict
from typing import (
    DefaultDict,
    Dict,
    FrozenSet,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Union,
)
import nltk
from nltk.corpus.reader import documents
from nltk.tag import mapping
from nltk.text import namedtuple
from numpy.core.multiarray import flagsobj
from typing_extensions import Doc

from nltk import StemmerI
from nltk.corpus import CategorizedTaggedCorpusReader
import numpy as np
from numpy.linalg import norm
from nltk.stem.snowball import SnowballStemmer, stopwords
from nltk.tokenize import word_tokenize


### File IO and processing


# We are going to inherit from NamedTuple so that ____init__, __repr__, etc. are automatically generated for us.
# This is just a convenient way to store the document information.
class Document(NamedTuple):
    doc_id: int
    author: List[str]
    title: List[str]
    keyword: List[str]
    abstract: List[str]

    def sections(self) -> List[List[str]]:
        return [self.author, self.title, self.keyword, self.abstract]

    def __repr__(self):
        return (
            f"doc_id: {self.doc_id}\n"
            + f"  author: {self.author}\n"
            + f"  title: {self.title}\n"
            + f"  keyword: {self.keyword}\n"
            + f"  abstract: {self.abstract}"
        )


TermVector = Mapping[str, Union[float, int]]
CATAGORY = str


def read_stopwords(file) -> Set[str]:
    """
    returns a set containing all the tokens in a file


    NOTE: By itterating over the lines as a generator this code
    has been made memory efficient, so that it can read large files without running out of memory.
    If you read the whole file into a string, then split, then convert to a set, that would be less memory efficient.

    @param file: the file to be read

    @returns set:
    """
    with open(file) as f:
        return {token for line in f for token in line.split()}


# Read all the stop words
stop_words: Set[str] = read_stopwords("commonwords.txt")

# HACK: This here creates a word stemmer. A stemmer is an obejct that can be used to stem words.
# Running -> ran, runs -> run, etc. Stemming is a common preprocessing step in IR systems.
stemmer: StemmerI = SnowballStemmer("english")


def read_rels(file):
    """
    Reads the file of related documents and returns a dictionary that maps {query id -> list of related documents}
    """
    # dictionary to store the related querys with documents
    related_query_doc: Dict[int, List[int]] = {}
    with open(file) as f:
        # Appends a key value pair where value is a list of related documents
        for line in f:
            line_list: List[str] = line.strip().split()
            assert len(line_list) == 2, "Invalid line found in file"
            qid, rel = line_list
            qid = int(qid)
            rel = int(rel)

            # If the quirie ID has not been seen before, then add an empty list as the value
            if qid not in related_query_doc:
                related_query_doc[qid] = []
            related_query_doc[qid].append(rel)

    return related_query_doc


def read_docs(file) -> List[Document]:
    """
    Parses a formatted text corpus (like the CACM dataset) into a list of Document objects.

    This function reads a file line by line and separates the content into specific
    categories based on dot-prefixed markers (e.g., .I, .T, .A). The text within
    the title, author, keyword, and abstract sections is tokenized into lowercase
    words and stored in a structured format.

    Args:
        file (str or os.PathLike): The file path to the corpus text file (e.g., 'cacm.txt').

    Returns:
        list: A list of `Document` objects. Each `Document` is instantiated with:
            - id (int): The document ID (starting from 1).
            - authors (list of str): Lowercase tokens from the Author (.A) section.
            - title (list of str): Lowercase tokens from the Title (.T) section.
            - keywords (list of str): Lowercase tokens from the Keyword (.K) section.
            - abstract/words (list of str): Lowercase tokens from the Word (.W) section.

    Notes:
        - The input file must follow a specific marker structure:
          '.I <num>' marks the start of a new document.
          '.<char>' (where <char> is a letter) sets the active category for subsequent lines.
        - Requires `collections.defaultdict`, `re`, and `nltk.word_tokenize` to be imported.
        - Requires a `Document` class or namedtuple to be defined in the scope.
    """
    docs: List[DefaultDict[CATAGORY, List[str]]] = [defaultdict(list)]  # empty 0 index
    doc_id_to_index: Dict[int, int] = {}  # Stores document_ID -> list_index
    category: CATAGORY = ""  # Stores the last seen category

    with open(file) as f:
        i: int = 1  # Counter of the document
        id: int = 0
        for line in f:
            line = line.strip()
            if line.startswith(".I"):
                # ".I" represents the start of a new document, and the number following it is the document ID.
                # Create a new defaultdict to store the sections of the new document
                id: int = int(line[3:])
                doc_id_to_index[id] = i
                i += 1

                docs.append(defaultdict(list))

            # If it starts with a "." followed by any letter then its a category indicator
            elif re.match(r"\.\w", line):
                category = line[1]

            # If its not an ID nor a Document category then it must be the data payload for the last category
            elif line != "":
                assert category != "" and id == 0, (
                    f"Couldn't find any category before the data. {id=}, {category=}"
                )

                # Tokenize the line and add each document to the category
                for word in word_tokenize(line):
                    index: int = doc_id_to_index[id]
                    docs[index][category].append(word.lower())

    # Return a created document for each defaultdict
    return [
        Document(i + 1, d["A"], d["T"], d["K"], d["W"]) for i, d in enumerate(docs[1:])
    ]


def stem_doc(doc: Document) -> Document:
    """Returns a new Document with all words in its sections stemmed.

    Args:
        doc (Document): The original Document to process.

    Returns:
        Document: A new Document with stemmed text sections and the original ID.

    Notes:
        Requires a globally defined `stemmer` and a `doc.sections()` method.
    """

    return Document(
        doc.doc_id,
        *[[stemmer.stem(word) for word in section] for section in doc.sections()],  # pyright: ignore[reportArgumentType]
    )


def stem_docs_list(docs: List[Document]) -> List[Document]:
    """Returns a List of stemmed Document with all words in their sections stemmed.

    Args:
        doc (Document): The original Document to process.

    Returns:
        Document: A new Document with stemmed text sections and the original ID.

    Notes:
        Requires a globally defined `stemmer` and a `doc.sections()` method.
    """
    return [stem_doc(doc) for doc in docs]


def remove_stopwords_doc(doc: Document) -> Document:
    """
    Filters out stop words from the sections of a Document and returns a new Document with the filtered sections.

    Args:
        doc (Document): The original Document to process.

    Returns:
        Document: A new Document with filted text from stop words

    Notes:
        Requires nltk.stem.snowball.stopwords and a `doc.sections()` method.
    """

    return Document(
        doc.doc_id,
        *[[word for word in sec if word not in stopwords] for sec in doc.sections()],  # pyright: ignore[reportOperatorIssue]
    )


def remove_stopwords(docs: List[Document]):
    """Removes all the stop words for a collections of document

    Args:
        doc (Document): The original Document to process.

    Returns:
        Document: A new Document with stemmed text sections and the original ID.

    Notes:
        Requires a globally defined `stemmer` and a `doc.sections()` method.
    """

    return [remove_stopwords_doc(doc) for doc in docs]


### Term-Document Matrix


class TermWeights(NamedTuple):
    author: float
    title: float
    keyword: float
    abstract: float


def compute_doc_freqs(docs: List[Document]):
    """
    Computes document frequency, i.e. how many documents contain a specific word

    Args:
        docs: The list of documents
    """
    freq = Counter()
    for doc in docs:
        # Create a new set for each document so that repeated words in the same document only count once for document frequency
        words_set = set()
        for sec in doc.sections():
            for word in sec:
                words_set.add(word)
        for word in words_set:
            freq[word] += 1
    return freq


def compute_tf(doc: Document, weights: TermWeights) -> TermVector:
    """
    Computes the Weighted Term Frequency (TF) vector for a single document.

    Unlike standard term frequency which counts raw occurrences, this function
    calculates a score for each word based on the section(s) of the document
    in which it appears. Words found in higher weighted sections (like the title)
    receive a larger boost to their frequency score.

    Args:
        doc (Document): The parsed Document object containing tokenized lists
            for `author`, `keyword`, `title`, and `abstract`.
        weights (TermWeights): An object defining the numeric multipliers
            for each document section (e.g., weights.title = 5.0).

    Returns:
        dict: A dictionary mapping each unique word (str) in the document to
            its total weighted frequency score (float).

    Notes:
        - Requires `collections.defaultdict` to be imported.
    """
    vec = defaultdict(float)
    for word in doc.author:
        vec[word] += weights.author
    for word in doc.keyword:
        vec[word] += weights.keyword
    for word in doc.title:
        vec[word] += weights.title
    for word in doc.abstract:
        vec[word] += weights.abstract
    return dict(vec)  # convert back to a regular dict


def compute_tfidf(doc: Document, doc_freqs: TermVector, weights: TermWeights, N: int):
    """
    Computes the TF-IDF vector for a single document.
    Uses the formula: Term_Frequency(word) * log(N / Document_Frequency(word)),
    where N is the total number of documents in the corpus.
    """
    assert len(doc_freqs) != 0, "Document frequencies cannot be empty"

    tf_idf: TermVector = {}
    tf: TermVector = compute_tf(doc, weights)
    epsilon: float = 1e-10  # small constant to prevent division by zero

    # Because 'tf' already contains all unique words in the doc,
    # we can just loop through it directly
    for word, term_frequency in tf.items():
        # Safely get the document frequency
        document_frequency: float = doc_freqs.get(word, 0)

        # Calculate and store the score
        tf_idf[word] = term_frequency * (
            math.log(N) - math.log(document_frequency + epsilon)
        )

    return tf_idf


def compute_boolean(doc: Document) -> TermVector:
    vec: TermVector = {}

    for sec in doc.sections():
        for token in sec:
            vec[token] = 1.0

    return vec


### Vector Similarity


def dictdot(x: TermVector, y: TermVector) -> float:
    """
    Computes the dot product of vectors x and y, represented as sparse dictionaries.

    Args:
        x: First vector represented as a dictionary mapping terms to their weights.
        y: Second vector represented as a dictionary mapping terms to their weights.

    return:
        computed dot product as a float
    """
    keys = list(x.keys() if (len(x) < len(y)) else y.keys())
    return sum(x.get(key, 0) * y.get(key, 0) for key in keys)


def cosine_sim(
    x: TermVector, y: TermVector, norms: DefaultDict[FrozenSet[TermVector], float]
) -> float:
    """
    Computes the cosine similarity between two sparse term vectors represented as dictionaries.

    Args:
        x: First vector represented as a dictionary mapping terms to their weights.
        y: Second vector represented as a dictionary mapping terms to their weights.

    Returns:
        (float) the computed similarity
    """
    num = dictdot(x, y)
    if num == 0:
        return 0

    # Convert the dictionary into a hashable frozenset of items to use as a key for caching the norms
    x_key: frozenset = frozenset(x.items())
    y_key: frozenset = frozenset(y.items())

    x_norm = norms[x_key]
    y_norm = norms[y_key]

    if x_norm == 0:
        x_norm = np.linalg.norm(list(x.values()))
        norms[x_key] = float(x_norm)

    if y_norm == 0:
        y_norm = np.linalg.norm(list(y.values()))
        norms[y_key] = float(y_norm)

    return num / float(x_norm * y_norm)


def dice_sim(x: TermVector, y: TermVector) -> float:
    """
    Computes the Dice similarity between two sparse term vectors.

    This is often used in NLP to find how many features are shared
    relative to the total number of features available.
    """
    # Numerator: 2 times the dot product (intersection of weights)
    num = 2 * dictdot(x, y)

    # Denominator: The sum of all weights in both vectors
    denominator = sum(x.values()) + sum(y.values())

    # Avoid division by zero if both dictionaries are empty
    if denominator == 0:
        return 0.0

    return num / denominator


def jaccard_sim(x: TermVector, y: TermVector) -> float:
    """
    Computes the Jaccard similarity (Intersection over Union). Formula: |X ∩ Y| / (|X| + |Y| - |X ∩ Y|)

    Useful when you want to penalize vectors that have many unique
    terms that do not appear in the other vector.
    """
    # Intersection
    num: float = dictdot(x, y)

    # Union: Sum of weights minus the intersection (to avoid double-counting)
    denominator: float = sum(x.values()) + sum(y.values()) - num

    if denominator == 0:
        return 0.0

    return num / denominator


def overlap_sim(x, y) -> float:
    """
    Computes the Overlap coefficient.
    Formula: |X ∩ Y| / min(|X|, |Y|)

    If vector X is a complete subset of vector Y (or vice versa),
    this will return 1.0, regardless of how much larger Y is.
    """
    num: float = dictdot(x, y)

    # Corrected typo: 'deniminator' -> 'denominator'
    denominator: float = min(sum(x.values()), sum(y.values()))

    if denominator == 0:
        return 0.0

    return num / denominator


### Precision/Recall


def interpolate(x1, y1, x2, y2, x):
    """
    interpolates the y value for a given x based on two known points (x1, y1) and (x2, y2) using linear interpolation.
    """
    m = (y2 - y1) / (
        x2 - x1
    )  # Calculate the slope of the line between the two points (x1, y1) and (x2, y2)
    b = y1 - m * x1  # Calculates the intercept of the line using the slope
    return (
        m * x + b
    )  # interpolates the third point from the linear regression fitted with the two points


def precision_at(at_recall: float, results: List[int], relevant: List[int]) -> float:
    """
    This function should compute the precision at the specified recall level.
    If the recall level is in between two points, you should do a linear interpolation
    between the two closest points. For example, if you have 4 results
    (recall 0.25, 0.5, 0.75, and 1.0), and you need to compute recall @ 0.6, then do something like

    interpolate(0.5, prec @ 0.5, 0.75, prec @ 0.75, 0.6)

    Note that there is implicitly a point (recall=0, precision=1).

    `results` is a sorted list of document ids
    `relevant` is a list of relevant documents
    """

    length: int = len(results)

    # initally precision = 1 since we haven't seen any non-relevant documents, and recall = 0 since we haven't seen any relevant documents
    precision: float = 1.0
    recall: float = 0.0

    # Dynamic variable to store last seen recall and precision values for interpolation
    last_recall_and_percision: tuple = (recall, precision)

    # Convert all the relevant document id's to a set so that we can have an O(1) lookup
    relevant_doc_ids: Set[int] = set(relevant)

    assert len(relevant_doc_ids) == len(relevant), (
        "There is a duplicate id in the relevant document ids"
    )

    # Initally every relevant document is a false negative, and every non-relevant document is a true negative
    false_negatives: int = len(relevant_doc_ids)

    # NOTE: only used for assertion, to check if there are no duplicate document ids in the results
    seen_before: Set[int] = set()

    # Store the TP and FP
    true_posetive = false_posetive = 0
    for id in results:
        if id in relevant_doc_ids:
            true_posetive += 1

            # ASSERTION BLOCK:
            if id in seen_before:
                raise ValueError("Duplicate document id found in results")
            seen_before.add(id)

            # Update the false negatives count since we have seen one of the relevant documents
            false_negatives -= 1

        else:
            false_posetive += 1

        precision = true_posetive / (true_posetive + false_posetive)
        recall = true_posetive / (true_posetive + false_negatives)

        # Early stop if we have reached the recall level we want
        if recall >= at_recall:
            break

        last_recall_and_percision = (recall, precision)

    return interpolate(
        last_recall_and_percision[0],
        last_recall_and_percision[1],
        recall,
        precision,
        at_recall,
    )


def mean_precision1(results, relevant):
    return (
        precision_at(0.25, results, relevant)
        + precision_at(0.5, results, relevant)
        + precision_at(0.75, results, relevant)
    ) / 3


def mean_precision2(results, relevant):
    return 0  # TODO: implement


def norm_recall(results, relevant):
    return 0  # TODO: implement


def norm_precision(results, relevant):
    return 0  # TODO: implement


### Extensions

# TODO: put any extensions here


### Search


def experiment():
    docs = read_docs("cacm.raw")
    queries = read_docs("query.raw")
    rels = read_rels("query.rels")
    stopwords = read_stopwords("common_words")

    term_funcs = {"tf": compute_tf, "tfidf": compute_tfidf, "boolean": compute_boolean}

    sim_funcs = {
        "cosine": cosine_sim,
        "jaccard": jaccard_sim,
        "dice": dice_sim,
        "overlap": overlap_sim,
    }

    permutations = [
        term_funcs,
        [False, True],  # stem
        [False, True],  # remove stopwords
        sim_funcs,
        [
            TermWeights(author=1, title=1, keyword=1, abstract=1),
            TermWeights(author=1, title=3, keyword=4, abstract=1),
            TermWeights(author=1, title=1, keyword=1, abstract=4),
        ],
    ]

    print(
        "term",
        "stem",
        "removestop",
        "sim",
        "termweights",
        "p_0.25",
        "p_0.5",
        "p_0.75",
        "p_1.0",
        "p_mean1",
        "p_mean2",
        "r_norm",
        "p_norm",
        sep="\t",
    )

    # This loop goes through all permutations. You might want to test with specific permutations first
    for term, stem, removestop, sim, term_weights in itertools.product(*permutations):
        processed_docs, processed_queries = process_docs_and_queries(
            docs, queries, stem, removestop, stopwords
        )
        doc_freqs = compute_doc_freqs(processed_docs)
        doc_vectors = [
            term_funcs[term](doc, doc_freqs, term_weights) for doc in processed_docs
        ]

        metrics = []

        for query in processed_queries:
            query_vec = term_funcs[term](query, doc_freqs, term_weights)
            results = search(doc_vectors, query_vec, sim_funcs[sim])
            # results = search_debug(processed_docs, query, rels[query.doc_id], doc_vectors, query_vec, sim_funcs[sim])
            rel = rels[query.doc_id]

            metrics.append(
                [
                    precision_at(0.25, results, rel),
                    precision_at(0.5, results, rel),
                    precision_at(0.75, results, rel),
                    precision_at(1.0, results, rel),
                    mean_precision1(results, rel),
                    mean_precision2(results, rel),
                    norm_recall(results, rel),
                    norm_precision(results, rel),
                ]
            )

        averages = [
            f"{np.mean([metric[i] for metric in metrics]):.4f}"
            for i in range(len(metrics[0]))
        ]
        print(
            term,
            stem,
            removestop,
            sim,
            ",".join(map(str, term_weights)),
            *averages,
            sep="\t",
        )

        return  # TODO: just for testing; remove this when printing the full table


def process_docs_and_queries(docs, queries, stem, removestop, stopwords):
    processed_docs = docs
    processed_queries = queries
    if removestop:
        processed_docs = remove_stopwords(processed_docs)
        processed_queries = remove_stopwords(processed_queries)
    if stem:
        processed_docs = stem_docs_list(processed_docs)
        processed_queries = stem_docs_list(processed_queries)
    return processed_docs, processed_queries


def search(doc_vectors, query_vec, sim):
    results_with_score = [
        (doc_id + 1, sim(query_vec, doc_vec))
        for doc_id, doc_vec in enumerate(doc_vectors)
    ]
    results_with_score = sorted(results_with_score, key=lambda x: -x[1])
    results = [x[0] for x in results_with_score]
    return results


def search_debug(docs, query, relevant, doc_vectors, query_vec, sim):
    results_with_score = [
        (doc_id + 1, sim(query_vec, doc_vec))
        for doc_id, doc_vec in enumerate(doc_vectors)
    ]
    results_with_score = sorted(results_with_score, key=lambda x: -x[1])
    results = [x[0] for x in results_with_score]

    print("Query:", query)
    print("Relevant docs: ", relevant)
    print()
    for doc_id, score in results_with_score[:10]:
        print("Score:", score)
        print(docs[doc_id - 1])
        print()


if __name__ == "__main__":
    experiment()
