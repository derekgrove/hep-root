"""streamer_info.py <file.root> <out.bin>: the StreamerInfo record (uncompressed) of a small ROOT file."""
import struct, sys
raw = open(sys.argv[1], "rb").read()
assert raw[:4] == b"root"
version, begin, end, seek_free, nbytes_free, nfree, nbytes_name, units, compress, seek_info, nbytes_info = struct.unpack(">iiiiiiiBiii", raw[4:4 + 41])
assert version < 1000000 and compress == 0, (version, compress)
key = raw[seek_info:seek_info + nbytes_info]
nbytes, kv, objlen, dt, keylen = struct.unpack(">ihiIh", key[:16])
record = key[keylen:]
assert len(record) == objlen, (len(record), objlen)
open(sys.argv[2], "wb").write(record)
print(f"{sys.argv[1]}: StreamerInfo key of {keylen} bytes, record of {objlen} bytes")
