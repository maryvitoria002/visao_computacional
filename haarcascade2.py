import cv2

# Carrega a imagem
imagem = cv2.imread('./Images/maverick.png')

#Transforma a imagem em cinza
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

#Faz a detecção
detector_facial = cv2.CascadeClassifier('.\Cascades\haarcascade_frontalface_default.xml')

#Quanto maior o scalefactor maior a escala da imagem, ent é bom pra identificar objetos que estao mais pequeninos
#o minneighbors indica o numero deretanguls candidatos para se escolhr um triangulo final, ou seja
#quanto maior esse valor, maior a certeza de que as faces sao faces
#o Minsize indica qual o tamanho minimo das faces pra haver a detecçao
deteccoes = detector_facial.detectMultiScale(imagem_cinza, scaleFactor=1.07, minNeighbors=5, minSize=(102,102), maxSize=(190,190))


#consegui n, desisti. o maximo que consegui foi 2 quadrados alem

for x,y,w,h in deteccoes:
    print(w, h)
    cv2.rectangle(imagem, (x,y), (x + w, y + h), (0,255,0), 5)

cv2.imshow('Imagem', imagem)
cv2.waitKey(0)  # Espera uma tecla