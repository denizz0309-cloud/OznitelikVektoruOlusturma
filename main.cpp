
#include <iostream>
#include <vector>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Kosinus benzerligi hesaplama
double kosinusBenzerligi(const vector<float>& v1,
    const vector<float>& v2)
{
    if (v1.size() != v2.size() || v1.empty())
        return 0.0;

    double carpim = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;

    for (size_t i = 0; i < v1.size(); i++)
    {
        carpim += v1[i] * v2[i];
        norm1 += v1[i] * v1[i];
        norm2 += v2[i] * v2[i];
    }

    if (norm1 == 0.0 || norm2 == 0.0)
        return 0.0;

    return carpim / (sqrt(norm1) * sqrt(norm2));
}

// Mat verisini vector<float> formatina donusturme
vector<float> matToVector(const Mat& mat)
{
    Mat duzMat;
    mat.convertTo(duzMat, CV_32F);
    duzMat = duzMat.reshape(1, 1);

    vector<float> sonuc(duzMat.total());

    for (size_t i = 0; i < duzMat.total(); i++)
        sonuc[i] = duzMat.at<float>(0, (int)i);

    return sonuc;
}

// Renk histogrami
vector<float> renkHistogramiOlustur(const Mat& roi)
{
    Mat hsv;
    cvtColor(roi, hsv, COLOR_BGR2HSV);

    int kanal[] = { 0, 1, 2 };
    int histogramBoyutlari[] = { 8, 8, 8 };

    float hAralik[] = { 0, 180 };
    float sAralik[] = { 0, 256 };
    float vAralik[] = { 0, 256 };

    const float* araliklar[] = {
        hAralik, sAralik, vAralik
    };

    Mat histogram;

    calcHist(
        &hsv,
        1,
        kanal,
        Mat(),
        histogram,
        3,
        histogramBoyutlari,
        araliklar
    );

    normalize(histogram, histogram, 1.0, 0.0, NORM_L1);

    return matToVector(histogram);
}

// LBP histogrami
vector<float> lbpHistogramiOlustur(const Mat& roi)
{
    Mat gri;
    cvtColor(roi, gri, COLOR_BGR2GRAY);

    Mat lbp = Mat::zeros(
        gri.rows - 2,
        gri.cols - 2,
        CV_8UC1
    );

    for (int y = 1; y < gri.rows - 1; y++)
    {
        for (int x = 1; x < gri.cols - 1; x++)
        {
            uchar merkez = gri.at<uchar>(y, x);
            unsigned char kod = 0;

            kod |= (gri.at<uchar>(y - 1, x - 1) >= merkez) << 7;
            kod |= (gri.at<uchar>(y - 1, x) >= merkez) << 6;
            kod |= (gri.at<uchar>(y - 1, x + 1) >= merkez) << 5;
            kod |= (gri.at<uchar>(y, x + 1) >= merkez) << 4;
            kod |= (gri.at<uchar>(y + 1, x + 1) >= merkez) << 3;
            kod |= (gri.at<uchar>(y + 1, x) >= merkez) << 2;
            kod |= (gri.at<uchar>(y + 1, x - 1) >= merkez) << 1;
            kod |= (gri.at<uchar>(y, x - 1) >= merkez);

            lbp.at<uchar>(y - 1, x - 1) = kod;
        }
    }

    int kanal[] = { 0 };
    int histogramBoyutu[] = { 256 };
    float aralik[] = { 0, 256 };
    const float* araliklar[] = { aralik };

    Mat histogram;

    calcHist(
        &lbp,
        1,
        kanal,
        Mat(),
        histogram,
        1,
        histogramBoyutu,
        araliklar
    );

    normalize(histogram, histogram, 1.0, 0.0, NORM_L1);

    return matToVector(histogram);
}

// HOG ozellik vektoru
vector<float> hogOzelligiOlustur(const Mat& roi)
{
    Mat boyutlandirilmis;
    Mat gri;

    resize(roi, boyutlandirilmis, Size(128, 128));
    cvtColor(boyutlandirilmis, gri, COLOR_BGR2GRAY);

    HOGDescriptor hog(
        Size(128, 128),
        Size(16, 16),
        Size(8, 8),
        Size(8, 8),
        9
    );

    vector<float> ozellikler;
    hog.compute(gri, ozellikler);

    return ozellikler;
}

// ROI secme fonksiyonu
Mat roiSec(const Mat& resim, const string& pencereAdi)
{
    namedWindow(pencereAdi, WINDOW_NORMAL);
    imshow(pencereAdi, resim);

    cout << "\n" << pencereAdi << " icin ROI secin." << endl;
    cout << "Fare ile alan secin, ENTER veya SPACE ile onaylayin." << endl;
    cout << "Iptal etmek icin C tusuna basin." << endl;

    Rect alan = selectROI(pencereAdi, resim, false, false);

    destroyWindow(pencereAdi);

    if (alan.width <= 0 || alan.height <= 0)
        return Mat();

    return resim(alan).clone();
}

int main()
{
    // Iki resmi yukle
    Mat birinciResim = imread("resim.png");
    Mat ikinciResim = imread("resim2.png");

    if (birinciResim.empty() || ikinciResim.empty())
    {
        cout << "Resimler yuklenemedi!" << endl;
        cout << "resim.png ve resim2.png dosyalarini kontrol edin." << endl;
        return -1;
    }

    cout << "Iki resim basariyla yuklendi." << endl;

    cout << "Birinci resim: "
        << birinciResim.cols << " x "
        << birinciResim.rows << endl;

    cout << "Ikinci resim: "
        << ikinciResim.cols << " x "
        << ikinciResim.rows << endl;

    // Iki resimden ROI sec
    Mat birinciROI = roiSec(birinciResim, "Birinci Resim - ROI");
    if (birinciROI.empty())
    {
        cout << "Birinci ROI secilmedi!" << endl;
        return -1;
    }

    Mat ikinciROI = roiSec(ikinciResim, "Ikinci Resim - ROI");
    if (ikinciROI.empty())
    {
        cout << "Ikinci ROI secilmedi!" << endl;
        return -1;
    }

    // LBP icin minimum boyut kontrolu
    if (birinciROI.cols < 3 || birinciROI.rows < 3 ||
        ikinciROI.cols < 3 || ikinciROI.rows < 3)
    {
        cout << "ROI bolgeleri cok kucuk!" << endl;
        return -1;
    }

    // Secilen ROI goruntulerini goster
    imshow("Birinci Secilen ROI", birinciROI);
    imshow("Ikinci Secilen ROI", ikinciROI);

    // 1. RENK HISTOGRAMI
    vector<float> renk1 = renkHistogramiOlustur(birinciROI);
    vector<float> renk2 = renkHistogramiOlustur(ikinciROI);

    // 2. LBP HISTOGRAMI
    vector<float> lbp1 = lbpHistogramiOlustur(birinciROI);
    vector<float> lbp2 = lbpHistogramiOlustur(ikinciROI);

    // 3. HOG OZELLIKLERI
    vector<float> hog1 = hogOzelligiOlustur(birinciROI);
    vector<float> hog2 = hogOzelligiOlustur(ikinciROI);

    // Vektor boyutlarini yazdir
    cout << "\n===== OZELLIK VEKTORLERI =====" << endl;

    cout << "\nRENK HISTOGRAMI" << endl;
    cout << "Birinci vektor boyutu: " << renk1.size() << endl;
    cout << "Ikinci vektor boyutu: " << renk2.size() << endl;

    cout << "\nLBP HISTOGRAMI" << endl;
    cout << "Birinci vektor boyutu: " << lbp1.size() << endl;
    cout << "Ikinci vektor boyutu: " << lbp2.size() << endl;

    cout << "\nHOG OZELLIGI" << endl;
    cout << "Birinci vektor boyutu: " << hog1.size() << endl;
    cout << "Ikinci vektor boyutu: " << hog2.size() << endl;

    // 4. BENZERLIK HESAPLAMA
    double renkBenzerlik = kosinusBenzerligi(renk1, renk2);
    double lbpBenzerlik = kosinusBenzerligi(lbp1, lbp2);
    double hogBenzerlik = kosinusBenzerligi(hog1, hog2);

    cout << "\n==================================" << endl;
    cout << "       BENZERLIK SONUCLARI" << endl;
    cout << "==================================" << endl;

    cout << "Renk histogrami: "
        << renkBenzerlik * 100 << " %" << endl;

    cout << "LBP: "
        << lbpBenzerlik * 100 << " %" << endl;

    cout << "HOG: "
        << hogBenzerlik * 100 << " %" << endl;

    cout << "==================================" << endl;

    // Vektorlerin ilk 20 degerini goster
    cout << "\nRENK - ILK 20 DEGER" << endl;
    for (int i = 0; i < min(20, (int)renk1.size()); i++)
        cout << renk1[i] << " ";

    cout << "\n\nLBP - ILK 20 DEGER" << endl;
    for (int i = 0; i < min(20, (int)lbp1.size()); i++)
        cout << lbp1[i] << " ";

    cout << "\n\nHOG - ILK 20 DEGER" << endl;
    for (int i = 0; i < min(20, (int)hog1.size()); i++)
        cout << hog1[i] << " ";

    cout << "\n\nPencereleri kapatmak icin bir tusa basin." << endl;

    waitKey(0);
    destroyAllWindows();

    return 0;
}
