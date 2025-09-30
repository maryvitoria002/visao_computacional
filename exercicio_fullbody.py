import cv2

imagem = cv2.imread('./Images/people3.jpg')

imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

detectar_fullbody = cv2.CascadeClassifier('./Cascades/fullbody.xml')

deteccoes = detectar_fullbody.detectMultiScale(imagem_cinza, scaleFactor=1.1)

for x, y, w, h in deteccoes:
    print (w,h)
    cv2.rectangle(imagem, (x, y), (x + w, y + h), (234, 23, 100), 2)

cv2.imshow('Imagem', imagem)
cv2.waitKey()