keys = ['a','b','c','d','a']
values = [1,2,3,4,5,6]  

# this line shows dict comprehension here  
d = { k:v for (k,v) in zip(keys, values)}  

# We can use below too
# d = dict(zip(keys, values))  

print (d)