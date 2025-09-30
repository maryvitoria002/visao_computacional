import cv2

#lendo a imagem
imagem = cv2.imread('./Images/clock.jpg')
#transformando ela em cinza
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
print(imagem_cinza)


detector_relogio = cv2.CascadeClassifier('./Cascades/clocks.xml')

deteccoes = detector_relogio.detectMultiScale(imagem_cinza, scaleFactor=1.01, maxSize=(100,100), minSize=(60, 60), minNeighbors=1)

for x, y, w, h in deteccoes:
    print (w, h)
    cv2.rectangle(imagem, (x, y), (x + w, y + h), (145,200,33), 5)

cv2.imshow('Imagem', imagem)
cv2.waitKey()