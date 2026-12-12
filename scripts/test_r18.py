"""Check the 128 x 256 CTA and R7's swizzled K/V allocations."""
from itertools import product

seen=set()
for w,lane,a,n,z in product(range(8),range(32),range(4),range(8),range(4)):
    row=w//4*64+a*16+lane//4+8*(z//2)
    col=w%4*64+n*8+lane%4*2+z%2
    assert (row,col) not in seen and row<128 and col<256
    seen.add((row,col))
assert len(seen)==32768

# The B stage has twice as many rows as the A stage. The physical
# swizzle phase depends on the actual base address, including slot.
for base,slot,k in product((0,512),range(2),range(0,128,32)):
    for is_b,height,start in [(False,128,base),(True,256,base+32768)]:
        covered=set()
        for w,lane,u in product(range(8),range(32),range(4)):
            if is_b:
                r=w%4*64+lane%8+8*(lane//16)
                c=16*((lane//8)%2)
            else:
                r=w//4*64+lane%16
                c=16*(lane//16)
            origin=start+r*128+((((start>>7)+r)&7)*16^c)
            ptr=((origin+slot*height*128)^k)+u*16*128
            logical=start+(slot*height+r+16*u)*128+c+k
            assert ptr==logical^(((logical>>7)&7)*16)
            covered.add(ptr)
        assert len(covered)==height*2

for d,n in [(64,64),(64,128),(128,64)]:
    offsets=set()
    for slot,kv,r,c in product(range(2),range(2),range(n),range(0,d,8)):
        src=(2*slot+kv)*n*d+(c//64)*n*64+r*64+c%64
        dst=(2*slot+kv)*n*d+(c//64)*n*64+r*64+((c%64)^((r&7)*8))
        assert dst==src^(((src//64)&7)*8)
        assert 0<=dst<4*n*d and dst not in offsets
        offsets.add(dst)
    assert len(offsets)*8==4*n*d
print('Wide CTA ownership, x4 fragment offsets and R7 TMA panel checks passed')
