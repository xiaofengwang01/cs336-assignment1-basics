# train a bpe tokenizer


from cs336_basics.pretokenization_example import find_chunk_boundaries
import os 
import regex as re 
from cProfile import Profile

def merge(bytes_list, merge_tuple):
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



def count_freq(token_byte_list):
    frequency_table = {}
    for token_bytes in token_byte_list:
        for byte,byte_after in zip(token_bytes[:-1],token_bytes[1:]):
            # count frequency
            frequency_table[(byte,byte_after)] = frequency_table.get((byte,byte_after),0) + 1

        sorted_frequency_table = dict(sorted(frequency_table.items(),key=lambda item: item[1]))
    return sorted_frequency_table


def bpe(special_tokens):
    with open("/nfs_global/S/wangxiaofeng/datasets/TinyStoriesV2-GPT4-valid.txt", "rb") as f:
        num_processes = os.cpu_count()
        boundaries = find_chunk_boundaries(f, num_processes*10, b"<|endoftext|>")
        f.seek(0)
        # from bytes to string(utf-8)
        first_chunk = f.read(boundaries[1]-boundaries[0]).decode(errors="ignore")
        
        # bpe algorithm
        pat = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        repattern = re.compile(pat)
        # get initial token list


        # initial vocabulary:
        vocabulary = {}
        for i in range(256):
            vocabulary[i] = bytes([i])
        vocabulary_size = 256
        
        
        tokens = re.findall(repattern,first_chunk)
        tokens = [t for t in tokens if t not in special_tokens]
        # remove special tokens
        
        token_byte_list:list[list[int]] = [ [] for _ in range(len(tokens))]
        for index,token in enumerate(tokens):
            for token_byte in token.encode():
                token_byte_list[index].append(bytes([token_byte]))   


        merge_list:list[tuple[bytes, bytes]] = []
        # stop criteria
        while vocabulary_size < 300:
            
            sorted_frequency_table = count_freq(token_byte_list)
        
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
    with Profile() as pr:
        voca, merge_list = bpe()
        print(merge_list)
        print(voca)
       

        pr.print_stats(sort='cumulative')
        # pr.dump_stats("cprofileresult.txt")


