def isFloat(i):
    try:
        float(i)
        return True
    except ValueError:
        return False
        
x='0.0008218402212461659 x2 5.880725095679373 + x3 x2 + x2 x2 * + + * -0.37952216492490254 + 0.5814154465480622 x0 ~ sin * ~ * x3 0.9026128892157984 + 4.5744583849229725 + 0.4409952972872765 x2 x3 * * * x0 0.8573221034817563 * 0.8598279062267117 * x1 sin ~ * + 1.1289605829062257 x3 + x1 ~ x2 sin + + x2 sech tanh x2 sin 0.7828632125736534 + + + + sin * x2 sech cos -0.2744327565635135 x3 sin tanh x3 + -0.00693940457889591 * + sin * + -12.086846678908486 x3 cos * cos cos x2 0.8180053097491592 * sin + x2 1.9709036564900433 * cos cos 1.2497683316059534 x3 + * x3 sin sech * * x3 sin ~ 1.2756535918114857 + x2 x3 + cos + x2 -2.589794474198887 x3 * * sin * x0 0.3139185314914683 * cos x0 cos -0.5009091926959025 -5.596135161691678 x2 + * + * x2 4.8713533757202025 x2 cos tanh * + + + + 0.0051219202951991874 * + 0.9686832179221246 x3 + x2 x2 x3 cos cos cos cos * * * cos x3 -2.63005601477866 + tanh -4.027212243892455 x3 tanh tanh * 2.927217523698869 x3 * + + x2 ~ 0.8837828046277006 x2 * x0 cos tanh sech * + + sech 0.003236585653006384 x2 x3 cos * cos x3 + * -0.011934768219678578 + * * + 0.23301750039595476 5.235098717291176e-07 -6.776959522070714 x2 + x3 * * x0 cos tanh x2 * cos sech * + +'

x = x.split()
print(len(x))
print(sum(isFloat(i) for i in x))
floats = [i for i in x if isFloat(i)]
print([(i, j) for (i,j) in enumerate(floats)])


