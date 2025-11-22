# train a bpe tokenizer


import cProfile
from cs336_basics.pretokenization_example import find_chunk_boundaries
import os 
import regex as re 
from cProfile import Profile
from multiprocessing.pool import Pool
from functools import partial
import time


def merge(chunk_bytes_list: list[list[bytes]], merge_tuple: tuple[bytes, bytes]) -> list[list[bytes]]:
    """Merge adjacent byte pairs inside every chunk.

    Args:
        chunk_bytes_list: Tokenized chunks where each chunk is a list of byte tokens
            (each token itself a ``bytes`` object).
        merge_tuple: The byte pair to merge whenever it occurs consecutively.

    Returns:
        A new nested list where all occurrences of ``merge_tuple`` have been replaced
        with their concatenated byte sequence.
    """
    new_chunk_bytes_list:list[list[bytes]] = []
    for bytes_list in chunk_bytes_list:
        new_list = []
        index = 0
        while index < len(bytes_list):
            if index + 1 < len(bytes_list) and  (bytes_list[index],bytes_list[index+1]) == merge_tuple:
                new_list.append(bytes_list[index] + bytes_list[index+1])
                index = index + 2
            else:
                new_list.append(bytes_list[index])
                index = index + 1
        new_chunk_bytes_list.append(new_list)
    return new_chunk_bytes_list


def count_freq(token_byte_list: list[list[bytes]]) -> dict[tuple[bytes, bytes], int]:
    """Count how often each adjacent byte pair occurs in the corpus.

    Args:
        token_byte_list: Nested list of byte tokens representing each document/chunk.

    Returns:
        Mapping from byte pairs to the number of times that pair occurs across all
        chunks.
    """
    frequency_table = {}
    for token_bytes in token_byte_list:
        for byte,byte_after in zip(token_bytes[:-1],token_bytes[1:]):
            # count frequency
            frequency_table[(byte,byte_after)] = frequency_table.get((byte,byte_after),0) + 1

        # sorted_frequency_table = dict(sorted(frequency_table.items(),key=lambda item: item[1]))
    return frequency_table


def pretoken(
    chunk: str,
    special_tokens: list[str] | None,
    pattern: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
) -> list[list[bytes]]:
    """Split a text chunk into byte-level tokens using the GPT-2 regex.

    Args:
        chunk: Raw text chunk that may contain multiple documents.
        special_tokens: Tokens that should be removed before regex tokenization.
        pattern: Unicode-aware regex that approximates GPT-2's tokenizer rules.

    Returns:
        Nested list where each inner list represents a token as its constituent bytes.
    """
    pat = re.compile(pattern)
    if special_tokens:
        for special_token in special_tokens:
            if special_token != "<|endoftext|>":
               chunk = chunk.replace(special_token,"")

    docs:list[str] = re.split(re.escape("<|endoftext|>"),chunk)
    doc_tokens: list[list[bytes]]= []
    for tokens in docs:
        for token in re.findall(pat,tokens):
            token = token.encode()
            doc_tokens.append([bytes([item]) for item in token])
    return doc_tokens


def bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte pair encoding (BPE) vocabulary on a text file.

    Args:
        input_path: Path to the UTF-8 text corpus.
        vocab_size: Desired vocabulary size (including special tokens and base bytes).
        special_tokens: Optional list of application-specific special tokens.

    Returns:
        A tuple ``(vocabulary, merge_list)`` where ``vocabulary`` maps token ids to
        byte strings and ``merge_list`` records the learned merges in order.
    """
    # "/nfs_global/S/wangxiaofeng/datasets/TinyStoriesV2-GPT4-valid.txt"
    with Pool() as pool:
        with open(input_path, "rb") as f:
            num_processes = os.cpu_count()
            if num_processes:
                boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
            else:
                boundaries = find_chunk_boundaries(f, 1, b"<|endoftext|>")
            f.seek(0)
            # from bytes to string(utf-8)
            raw_chunk_list:list[str] = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                f.seek(start)
                raw_chunk_list.append(f.read(end - start).decode("utf-8", errors="ignore"))
        
            
            pretoken_func = partial(pretoken,special_tokens=special_tokens)
            # parallel the pre-tokenization part
            
            chunk_bytes_list:list[list[list[bytes]]] = pool.map(pretoken_func,raw_chunk_list)
            # initial vocabulary:
            vocabulary = {}
            # Add special_token into vocabulary
            if special_tokens:
                for i,special_token in enumerate(special_tokens):
                    vocabulary[i] = special_token.encode()
                for i in range(256):
                    vocabulary[i+len(special_tokens)] = bytes([i])
                vocabulary_size = 256 + len(special_tokens)
            else:
                for i in range(256):
                    vocabulary[i] = bytes([i])

            merge_list:list[tuple[bytes, bytes]] = []
            # stop criteria
            while vocabulary_size < vocab_size:    
                # parallel the count-freq part
                
                frequency_table  = pool.map(count_freq,chunk_bytes_list)

                # merge different frequency table
                final_frequency_table:dict[tuple[bytes,bytes],int] = frequency_table[0]
                for table in frequency_table[1:]:
                    for key in table.keys():
                        if key in final_frequency_table:
                            final_frequency_table[key] += table[key]
                        else:
                            final_frequency_table[key] = table[key]
                # When frequency is same, take the lexicographically greater pair(According to page 8 of assignment)
                final_sorted_frequency_table = dict(sorted(final_frequency_table.items(),key=lambda item: (item[1], item[0])))
                byte_tuple = list(final_sorted_frequency_table.keys())[-1]
                merge_list.append(byte_tuple)

            
                vocabulary[vocabulary_size] = byte_tuple[0] + byte_tuple[1]
                vocabulary_size += 1

                merge_func = partial(merge,merge_tuple = merge_list[-1])
                
                chunk_bytes_list = pool.map(merge_func,chunk_bytes_list)
    return vocabulary,merge_list

if __name__ == '__main__':
    """Example entry point for quickly training and printing a BPE vocabulary."""
    # cProfile.run('main()')
    voca,merge_list = bpe("/nfs_global/S/wangxiaofeng/datasets/TinyStories_small.txt",300,["<|endoftext|>"]) 
    print(voca)
    print(merge_list)
