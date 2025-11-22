# train a bpe tokenizer


from pretokenization_example import find_chunk_boundaries
import os 
import regex as re 
from cProfile import Profile
from multiprocessing.pool import Pool


def merge(bytes_list:list[bytes], merge_tuple:tuple[bytes,bytes]) -> list[bytes]:
    new_list = []
    index = 0
    while index < len(bytes_list):
        if index + 1 < len(bytes_list) and  (bytes_list[index],bytes_list[index+1]) == merge_tuple:
            new_list.append(bytes_list[index] + bytes_list[index+1])
            index = index + 2
        else:
            new_list.append(bytes_list[index])
            index = index + 1
    return new_list


def count_freq(token_byte_list: list[bytes])->dict[bytes,int]:
    frequency_table = {}
    for token_bytes in token_byte_list:
        for byte,byte_after in zip(token_bytes[:-1],token_bytes[1:]):
            # count frequency
            frequency_table[(byte,byte_after)] = frequency_table.get((byte,byte_after),0) + 1

        sorted_frequency_table = dict(sorted(frequency_table.items(),key=lambda item: item[1]))
    return sorted_frequency_table


def pretoken(chunk:str,pattern:str=r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",special_tokens:list[str] | None = ["<|endoftext|>"]) -> list[list[bytes]]:
    pat = re.compile(pattern)
    if special_tokens:
        for special_token in special_tokens:
            docs:list[str] = re.split(re.escape(special_token),chunk)
    
    doc_tokens: list[list[str]]= []
    for tokens in docs:
        for token in re.findall(pat,tokens):
            token:bytes = token.encode()
            doc_tokens.append([bytes([item]) for item in token])
    return doc_tokens

def bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens : list[str] | None = None) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # "/nfs_global/S/wangxiaofeng/datasets/TinyStoriesV2-GPT4-valid.txt"
    with open(input_path, "rb") as f:
        num_processes = os.cpu_count()
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        f.seek(0)
        # from bytes to string(utf-8)
        raw_chunk_list:list[str] = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            raw_chunk_list.append(f.read(end - start).decode("utf-8", errors="ignore"))
       
        # parallel the pre-tokenization part
        with Pool(os.cpu_count()) as pool:
            chunk_bytes_list:list[list[str]] = pool.map(pretoken,raw_chunk_list)
        # initial vocabulary:
        vocabulary = {}
        for i in range(256):
            vocabulary[i] = bytes([i])
        vocabulary_size = 256
        

        merge_list:list[tuple[bytes, bytes]] = []
        # stop criteria
        while vocabulary_size < vocab_size:    
            # parallel the count-freq part
            with Pool(os.cpu_count()) as pool:
                sorted_frequency_table  = pool.map(count_freq,chunk_bytes_list)

            # merge different frequency table
            # use cache to improve speed!!
            byte_tuple = list(sorted_frequency_table.keys())[-1]
            merge_list.append(byte_tuple)

            vocabulary_size += 1

            vocabulary[vocabulary_size] = byte_tuple[0] + byte_tuple[1]

            new_token_byte_list = []
            for byte_list in token_byte_list:
                new_token_byte_list.append(merge(byte_list,merge_list[-1]))
            token_byte_list = new_token_byte_list

    return vocabulary,merge_list


if __name__ == "__main__":
    with open("/nfs_global/S/wangxiaofeng/datasets/TinyStoriesV2-GPT4-valid.txt", "rb") as f:
        num_processes = os.cpu_count()
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        f.seek(0)
        raw_chunk_list:list[str] = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            raw_chunk_list.append(f.read(end - start).decode("utf-8", errors="ignore"))
        first_chunk = f.read(boundaries[1]-boundaries[0]).decode(errors="ignore")

    with Pool(os.cpu_count()) as pool:
        chunk_bytes_list:list[list[str]] = pool.map(pretoken,raw_chunk_list)
    
        sorted_frequency_table  = pool.map(count_freq,chunk_bytes_list)

        print(sorted_frequency_table[0])
        print(sorted_frequency_table[1])