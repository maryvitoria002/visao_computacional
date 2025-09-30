import cv2

imagem = cv2.imread('./Images/maverick.png')

imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

detector_facial = cv2.CascadeClassifier('.\Cascades\haarcascade_frontalface_default.xml')

deteccoes = detector_facial.detectMultiScale(imagem_cinza, scaleFactor=1.07, minNeighbors=5, minSize=(102,102), maxSize=(190,190))

#declarar uma nova variavel

detector_olhos =  cv2.CascadeClassifier('.\Cascades\haarcascade_eye.xml')

for x,y,w,h in deteccoes:
    cv2.rectangle(imagem, (x,y), (x + w, y + h), (0,255,0), 5)

deteccoes_olhos = detector_olhos.detectMultiScale(imagem_cinza,scaleFactor=1.09, minNeighbors=4, maxSize=(36,36))

for (x, y, w, h) in deteccoes_olhos:
    print(w, h)
    cv2.rectangle(imagem, (x, y), (x + w, y + h), (0,0,255), 2)
cv2.imshow('Imagem', imagem)
cv2.waitKey(0)  # Espera uma tecla