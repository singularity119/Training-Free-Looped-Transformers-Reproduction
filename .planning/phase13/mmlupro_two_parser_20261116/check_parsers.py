from parsers import strict,auto
c=list('abcdefghij')
assert strict('Final answer: (B)',c)=='B'
assert strict('Final answer: (J)\n \t',c)=='J'
assert strict('Final answer: (A)\nRetracted A\nFinal answer: (B)',c)=='B'
for x in [' Final answer: (B)','**Final answer: (B)**','Final answer: (B).','Final answer: (b)','Final answer:  (B)','Final answer：(B)','Final answer: B','Final answer: (K)','Final answer: (B) extra']:
 assert strict(x,c) is None,x
assert strict('Final answer: (E)',c[:4]) is None
assert auto('Final answer: (J)',c,False)['predicted_letter']=='J'
assert auto('Final answer: (J)',c,True) is None
assert auto('Final answer: (J) j',c,False)['predicted_letter']=='J'
assert auto('Final answer: (J) a',c,False) is None
assert auto('Final answer: (J)\nBut maybe A',c,False) is None
print('Parser boundary checks passed')
