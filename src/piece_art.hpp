#pragma once

#include <windows.h>
#include <objidl.h>
#include <algorithm>

namespace Gdiplus { using std::max; using std::min; }

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4458)
#endif
#include <gdiplus.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <array>
#include <memory>

namespace aegis {

class PieceArt {
    struct Sprite {
        IStream* stream = nullptr;
        std::unique_ptr<Gdiplus::Bitmap> bitmap;
    };
    ULONG_PTR token = 0;
    std::array<Sprite,12> sprites;

public:
    PieceArt();
    ~PieceArt();
    PieceArt(const PieceArt&) = delete;
    PieceArt& operator=(const PieceArt&) = delete;
    bool draw(HDC target,int piece,RECT square) const;
};

}
