// unstructured_fv_cfd_solver — an implicit, unstructured finite-volume
// Euler solver built entirely on `portable` primitives.
//
// The algorithm and mesh generator here are adapted from fvsand, a small
// finite-volume CFD mini-app written for a GPU-portability hackathon:
//   https://github.com/jsitaraman/fvsand
// Specifically, this reproduces fvsand's cell-based residual with its
// fastest implicit Jacobian-storage scheme:
//
//   residual     cell-based: first-order Roe flux with a Harten entropy
//                fix, summed over each cell's faces and divided by cell
//                volume.
//
//   implicit     block-Jacobi update solving (D - offdiag) dq = R:
//   update         - once per step, store only the 5x5 *diagonal* Jacobian
//                    block per cell (analytic left-state Roe linearization)
//                    in single precision.
//                 - each sweep, the off-diagonal contribution is applied
//                    matrix-free via the exact tangent-linear derivative of
//                    the flux w.r.t. the neighbor's dq (a forward-AD
//                    Jacobian-vector product) instead of loading a stored
//                    off-diagonal block.
//                This is the cheapest-per-sweep variant in fvsand: 25
//                floats/cell of storage, everything else recomputed as an
//                MVP -- fvsand calls this "istoreJac=5".
//
// Everything below is templated on the Jacobian scalar type T so the exact
// same kernels also run the double-precision twin of this scheme
// ("istoreJac=4" in fvsand) -- pass --compare to run both and see the
// storage/precision trade-off.
//
// Mesh: fvsand's mesh generator (StrandMesh) extrudes a closed triangulated
// surface into a mesh of triangular prisms along the surface normal, with a
// wall boundary at the surface and a farfield boundary at the outermost
// level. This example reproduces that extrusion and its cell2cell/
// face-normal/volume construction directly (host-side, one-time setup),
// then runs the residual/Jacobi solve through `portable`.
//
// Note: this is a single-rank, single-device example -- fvsand itself
// supports MPI domain decomposition across ranks/GPUs, which is out of
// scope here; the whole mesh is solved on one rank.
//
// Usage:
//   unstructured_fv_cfd_solver [mesh.tri] [nlevels] [nsteps] [nsave] [dt] [nsweep] [--compare]
//   unstructured_fv_cfd_solver --help
//
// Defaults point at the coarse sphere mesh bundled alongside this example
// (borrowed from fvsand's own test cases), with a dt conservative enough
// that both the single- and double-precision variants converge cleanly.

#include "portable.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <map>
#include <utility>
#include <algorithm>
#include <chrono>

#define GAMMA 1.4
#define GM1   0.4

// -----------------------------------------------------------------------
// Small dense linear algebra (mathops.h::invertMat5 / invertMat5_f, unified
// into one template).
// -----------------------------------------------------------------------
template<typename T>
PORTABLE_FUNCTION inline void invert_mat5(const T* A, const T* f, T* x)
{
    T b11,b21,b22,b31,b32,b33,b41,b42,b43,b44,b51,b52,b53,b54,b55;
    T u12,u13,u14,u15,u23,u24,u25,u34,u35,u45;
    T d1,d2,d3,d4,d5;

    b11 = T(1)/A[0];
    u12 = A[1]*b11; u13 = A[2]*b11; u14 = A[3]*b11; u15 = A[4]*b11;
    b21 = A[5];
    b22 = T(1)/(A[6]-b21*u12);
    u23 = (A[7]-b21*u13)*b22; u24 = (A[8]-b21*u14)*b22; u25 = (A[9]-b21*u15)*b22;
    b31 = A[10];
    b32 = A[11]-b31*u12;
    b33 = T(1)/(A[12]-b31*u13-b32*u23);
    u34 = (A[13]-b31*u14-b32*u24)*b33; u35 = (A[14]-b31*u15-b32*u25)*b33;
    b41 = A[15];
    b42 = A[16]-b41*u12;
    b43 = A[17]-b41*u13-b42*u23;
    b44 = T(1)/(A[18]-b41*u14-b42*u24-b43*u34);
    u45 = (A[19]-b41*u15-b42*u25-b43*u35)*b44;
    b51 = A[20];
    b52 = A[21]-b51*u12;
    b53 = A[22]-b51*u13-b52*u23;
    b54 = A[23]-b51*u14-b52*u24-b53*u34;
    b55 = T(1)/(A[24]-b51*u15-b52*u25-b53*u35-b54*u45);

    d1 = f[0]*b11;
    d2 = (f[1]-b21*d1)*b22;
    d3 = (f[2]-b31*d1-b32*d2)*b33;
    d4 = (f[3]-b41*d1-b42*d2-b43*d3)*b44;
    d5 = (f[4]-b51*d1-b52*d2-b53*d3-b54*d4)*b55;

    x[4]=d5;
    x[3]=d4-u45*d5;
    x[2]=d3-u34*x[3]-u35*d5;
    x[1]=d2-u23*x[2]-u24*x[3]-u25*d5;
    x[0]=d1-u12*x[1]-u13*x[2]-u14*x[3]-u15*d5;
}

// -----------------------------------------------------------------------
// Roe flux with Harten entropy fix (roe_flux3d.h::InterfaceFlux_Inviscid).
// Always evaluated in double, regardless of the Jacobian storage type T --
// this is exactly what fvsand does: the residual itself is never truncated,
// only the implicit Jacobian/sweep is. Grid speed is hardcoded to zero
// (fvsand's mesh here is static, non-deforming).
// -----------------------------------------------------------------------
PORTABLE_FUNCTION inline void roe_flux(
    double& f1, double& f2, double& f3, double& f4, double& f5,
    double ql1, double ql2, double ql3, double ql4, double ql5,
    double qr1, double qr2, double qr3, double qr4, double qr5,
    double dsx, double dsy, double dsz, int faceID)
{
    const double gm1 = GM1;
    if (faceID == -2) { // wall: pressure flux only, no dependence on qr
        double plft = gm1*(ql5 - 0.5*(ql2*ql2+ql3*ql3+ql4*ql4)/ql1);
        f1=0.0; f2=plft*dsx; f3=plft*dsy; f4=plft*dsz; f5=0.0;
        return;
    }
    const double eps = 1.e-6;

    double rlft=ql1, ulft=ql2/ql1, vlft=ql3/ql1, wlft=ql4/ql1;
    double plft=gm1*(ql5-0.5*(ql2*ql2+ql3*ql3+ql4*ql4)/ql1);
    double rlfti=1.0/rlft, rulft=ql2, rvlft=ql3, rwlft=ql4;
    double uvwl=0.5*(ulft*ulft+vlft*vlft+wlft*wlft);
    double elft=plft/gm1+rlft*uvwl;
    double hlft=(elft+plft)*rlfti;
    double clft=sqrt(gm1*(hlft-uvwl));

    double rrht=qr1, urht=qr2/qr1, vrht=qr3/qr1, wrht=qr4/qr1;
    double prht=gm1*(qr5-0.5*(qr2*qr2+qr3*qr3+qr4*qr4)/qr1);
    double rrhti=1.0/rrht, rurht=qr2, rvrht=qr3, rwrht=qr4;
    double uvwr=0.5*(urht*urht+vrht*vrht+wrht*wrht);
    double erht=prht/gm1+rrht*uvwr;
    double hrht=(erht+prht)*rrhti;
    double crht=sqrt(gm1*(hrht-uvwr));

    double rat=sqrt(rrht*rlfti);
    double rati=1.0/(rat+1.0);
    double rav=rat*rlft;
    double uav=(rat*urht+ulft)*rati;
    double vav=(rat*vrht+vlft)*rati;
    double wav=(rat*wrht+wlft)*rati;
    double hav=(rat*hrht+hlft)*rati;
    double uvw=0.5*(uav*uav+vav*vav+wav*wav);
    double cav=sqrt(gm1*(hav-uvw));

    double aq1=rrht-rlft, aq2=urht-ulft, aq3=vrht-vlft, aq4=wrht-wlft, aq5=prht-plft;

    double rr2=dsx*dsx+dsy*dsy+dsz*dsz;
    double rr=sqrt(rr2);
    double r0=1.0/rr, r1=dsx*r0, r2=dsy*r0, r3=dsz*r0;
    double r4=0.0; // faceSpeed, static grid

    double uu=r1*uav+r2*vav+r3*wav+r4;
    double c2=cav*cav, c2i=1.0/c2;

    double auu=fabs(uu), aupc=fabs(uu+cav), aumc=fabs(uu-cav);

    double uulft=r1*ulft+r2*vlft+r3*wlft+r4;
    double uurht=r1*urht+r2*vrht+r3*wrht+r4;
    double upclft=uulft+clft, upcrht=uurht+crht;
    double umclft=uulft-clft, umcrht=uurht-crht;

    double dauu=4.0*(uurht-uulft)+eps;
    double dauus = dauu>0.0 ? dauu : 0.0;
    if (auu <= 0.5*dauus) auu = auu*auu/dauu+0.25*dauu;

    double daupc=4.0*(upcrht-upclft)+eps;
    double daupcs = daupc>0.0 ? daupc : 0.0;
    if (aupc <= 0.5*daupcs) aupc = aupc*aupc/daupc+0.25*daupc;

    double daumc=4.0*(umcrht-umclft)+eps;
    double daumcs = daumc>0.0 ? daumc : 0.0;
    if (aumc <= 0.5*daumcs) aumc = aumc*aumc/daumc+0.25*daumc;

    double rcav=rav*cav;
    double aquu=uurht-uulft;
    double c2ih=0.5*c2i;
    double ruuav=auu*rav;
    double b1=auu*(aq1-c2i*aq5);
    double b2=c2ih*aupc*(aq5+rcav*aquu);
    double b3=c2ih*aumc*(aq5-rcav*aquu);
    double b4=b1+b2+b3;
    double b5=cav*(b2-b3);
    double b6=ruuav*(aq2-r1*aquu);
    double b7=ruuav*(aq3-r2*aquu);
    double b8=ruuav*(aq4-r3*aquu);

    aq1=b4;
    aq2=uav*b4+r1*b5+b6;
    aq3=vav*b4+r2*b5+b7;
    aq4=wav*b4+r3*b5+b8;
    aq5=hav*b4+(uu-r4)*b5+uav*b6+vav*b7+wav*b8-c2*b1/gm1;

    double aj=0.5*rr;
    double plar=plft+prht;
    double eplft=elft+plft, eprht=erht+prht;

    f1=aj*( rlft*uulft +  rrht*uurht           - aq1 );
    f2=aj*(rulft*uulft + rurht*uurht + r1*plar - aq2 );
    f3=aj*(rvlft*uulft + rvrht*uurht + r2*plar - aq3 );
    f4=aj*(rwlft*uulft + rwrht*uurht + r3*plar - aq4 );
    f5=aj*(eplft*uulft + eprht*uurht - r4*plar - aq5 );
}

// -----------------------------------------------------------------------
// Exact tangent-linear derivative of roe_flux w.r.t. the *right* state,
// applied as a Jacobian-vector product and accumulated (subtracted) into
// f1d..f5d (roe_flux3d.h::InterfaceFlux_Inviscid_d / _d_f). This is the
// matrix-free off-diagonal term in jacobiSweep4/5. A no-op on wall faces,
// since the wall flux never depends on qr.
// -----------------------------------------------------------------------
template<typename T>
PORTABLE_FUNCTION inline void roe_flux_jvp_right(
    T& f1d, T& f2d, T& f3d, T& f4d, T& f5d,
    T ql1, T ql2, T ql3, T ql4, T ql5,
    T qr1, T qr2, T qr3, T qr4, T qr5,
    T qr1d, T qr2d, T qr3d, T qr4d, T qr5d,
    T dsx, T dsy, T dsz, int faceID, T scaling)
{
    if (faceID == -2) return;
    const T gm1 = T(GM1);

    T ulft=ql2/ql1, vlft=ql3/ql1, wlft=ql4/ql1;
    T plft=gm1*(ql5-T(0.5)*(ql2*ql2+ql3*ql3+ql4*ql4)/ql1);
    T uvwl=T(0.5)*(ulft*ulft+vlft*vlft+wlft*wlft);
    T elft=plft/gm1+ql1*uvwl;
    T hlft=(elft+plft)/ql1;
    T clft=sqrt(gm1*(hlft-uvwl));

    T rrht=qr1, urht=qr2/qr1, vrht=qr3/qr1, wrht=qr4/qr1;
    T prht=gm1*(qr5-T(0.5)*(qr2*qr2+qr3*qr3+qr4*qr4)/qr1);

    T urhtd = -urht*qr1d/qr1 + qr2d/qr1;
    T vrhtd = -vrht*qr1d/qr1 + qr3d/qr1;
    T wrhtd = -wrht*qr1d/qr1 + qr4d/qr1;
    T prhtd = gm1*( T(0.5)*(qr2*qr2+qr3*qr3+qr4*qr4)*qr1d/(qr1*qr1)
                     - (qr2*qr2d+qr3*qr3d+qr4*qr4d)/qr1 + qr5d );

    T rrhti=T(1)/rrht;
    T rrhtid=-qr1d*rrhti*rrhti;

    T rurht=qr2, rvrht=qr3, rwrht=qr4;

    T uvwr=T(0.5)*(urht*urht+vrht*vrht+wrht*wrht);
    T uvwrd=urht*urhtd+vrht*vrhtd+wrht*wrhtd;

    T erht=prht/gm1+rrht*uvwr;
    T erhtd=prhtd/gm1+rrht*uvwrd+qr1d*uvwr;

    T hrht=(erht+prht)*rrhti;
    T hrhtd=(erht+prht)*rrhtid+(erhtd+prhtd)*rrhti;

    T rlfti=T(1)/ql1;
    T rat=sqrt(rrht*rlfti);
    T ratd=T(0.5)*qr1d*rlfti/rat;

    T rati=T(1)/(rat+T(1));
    T ratid=-rati*rati*ratd;

    T uav=(rat*urht+ulft)*rati;
    T vav=(rat*vrht+vlft)*rati;
    T wav=(rat*wrht+wlft)*rati;
    T hav=(rat*hrht+hlft)*rati;

    T uavd=(rat*urht+ulft)*ratid+(rat*urhtd+ratd*urht)*rati;
    T vavd=(rat*vrht+vlft)*ratid+(rat*vrhtd+ratd*vrht)*rati;
    T wavd=(rat*wrht+wlft)*ratid+(rat*wrhtd+ratd*wrht)*rati;
    T havd=(rat*hrht+hlft)*ratid+(rat*hrhtd+ratd*hrht)*rati;

    T uvw=T(0.5)*(uav*uav+vav*vav+wav*wav);
    T uvwd=uav*uavd+vav*vavd+wav*wavd;

    T cav=sqrt(gm1*(hav-uvw));
    T cavd=T(0.5)*gm1*(havd-uvwd)/cav;

    T aq1=rrht-ql1, aq2=urht-ulft, aq3=vrht-vlft, aq4=wrht-wlft, aq5=prht-plft;
    T aq1d=qr1d, aq2d=urhtd, aq3d=vrhtd, aq4d=wrhtd, aq5d=prhtd;

    T rr2=dsx*dsx+dsy*dsy+dsz*dsz;
    T rr=sqrt(rr2);
    T r0=T(1)/rr, r1=dsx*r0, r2=dsy*r0, r3=dsz*r0;
    T r4=T(0); // faceSpeed, static grid

    T uu=r1*uav+r2*vav+r3*wav+r4;
    T c2=cav*cav, c2i=T(1)/c2;

    T uud=r1*uavd+r2*vavd+r3*wavd;
    T c2d=T(2)*cav*cavd;
    T c2id=-c2d*c2i*c2i;

    T auu=fabs(uu), aupc=fabs(uu+cav), aumc=fabs(uu-cav);
    T auud=uu*uud/auu;
    T aupcd=(uu+cav)*(uud+cavd)/aupc;
    T aumcd=(uu-cav)*(uud-cavd)/aumc;

    T uulft=r1*ulft+r2*vlft+r3*wlft+r4;
    T uurht=r1*urht+r2*vrht+r3*wrht+r4;
    T crht = sqrt(gm1*(hrht-uvwr));
    T upclft=uulft+clft, upcrht=uurht+crht;
    T umclft=uulft-clft, umcrht=uurht-crht;

    T uurhtd = r1*urhtd + r2*vrhtd + r3*wrhtd;

    const T eps = T(1.e-6);
    T dauu = T(4)*(uurht-uulft)+eps;
    T dauus = dauu>T(0) ? dauu : T(0);
    if (auu <= T(0.5)*dauus) auu = auu*auu/dauu+T(0.25)*dauu;

    T daupc = T(4)*(upcrht-upclft)+eps;
    T daupcs = daupc>T(0) ? daupc : T(0);
    if (aupc <= T(0.5)*daupcs) aupc = aupc*aupc/daupc+T(0.25)*daupc;

    T daumc = T(4)*(umcrht-umclft)+eps;
    T daumcs = daumc>T(0) ? daumc : T(0);
    if (aumc <= T(0.5)*daumcs) aumc = aumc*aumc/daumc+T(0.25)*daumc;

    T rav = rat*ql1;   // rav = rat*rlft, rlft = ql1
    T ravd = ratd*ql1;
    T rcav = rav*cav;
    T aquu=uurht-uulft;
    T c2ih=T(0.5)*c2i;
    T ruuav=auu*rav;

    T rcavd = rav*cavd + ravd*cav;
    T aquud = uurhtd;
    T ruuavd = auu*ravd + auud*rav;

    T b1=auu*(aq1-c2i*aq5);
    T b2=c2ih*aupc*(aq5+rcav*aquu);
    T b3=c2ih*aumc*(aq5-rcav*aquu);
    T b4=b1+b2+b3;
    T b5=cav*(b2-b3);
    T b6=ruuav*(aq2-r1*aquu);
    T b7=ruuav*(aq3-r2*aquu);
    T b8=ruuav*(aq4-r3*aquu);

    T b1d = auu*(aq1d-c2i*aq5d-c2id*aq5) + auud*(aq1-c2i*aq5);
    T b2d = c2ih*aupc*(aq5d+rcav*aquud+rcavd*aquu) + c2ih*aupcd*(aq5+rcav*aquu)
            + T(0.5)*c2id*aupc*(aq5+rcav*aquu);
    T b3d = c2ih*aumc*(aq5d-rcav*aquud-rcavd*aquu) + c2ih*aumcd*(aq5-rcav*aquu)
            + T(0.5)*c2id*aumc*(aq5-rcav*aquu);
    T b4d = b1d+b2d+b3d;
    T b5d = cav*(b2d-b3d) + cavd*(b2-b3);
    T b6d = ruuav*(aq2d-r1*aquud) + ruuavd*(aq2-r1*aquu);
    T b7d = ruuav*(aq3d-r2*aquud) + ruuavd*(aq3-r2*aquu);
    T b8d = ruuav*(aq4d-r3*aquud) + ruuavd*(aq4-r3*aquu);

    aq1d = b4d;
    aq2d = uav*b4d + uavd*b4 + r1*b5d + b6d;
    aq3d = vav*b4d + vavd*b4 + r2*b5d + b7d;
    aq4d = wav*b4d + wavd*b4 + r3*b5d + b8d;
    aq5d = hav*b4d + havd*b4 + (uu-r4)*b5d + uud*b5
           + uav*b6d + uavd*b6 + vav*b7d + vavd*b7 + wav*b8d + wavd*b8
           - (c2*b1d + c2d*b1)/gm1;

    T aj = T(0.5)*rr;
    T eprht = erht + prht;
    T eprhtd = erhtd + prhtd;

    f1d = f1d - aj*(  rrht*uurhtd +   qr1d*uurht            - aq1d )*scaling;
    f2d = f2d - aj*( rurht*uurhtd +   qr2d*uurht + r1*prhtd - aq2d )*scaling;
    f3d = f3d - aj*( rvrht*uurhtd +   qr3d*uurht + r2*prhtd - aq3d )*scaling;
    f4d = f4d - aj*( rwrht*uurhtd +   qr4d*uurht + r3*prhtd - aq4d )*scaling;
    f5d = f5d - aj*( eprht*uurhtd + eprhtd*uurht - r4*prhtd - aq5d )*scaling;
}

// -----------------------------------------------------------------------
// Analytic diagonal Jacobian block: exact linearization of the Roe flux
// w.r.t. the *left* (owner-cell) state, accumulated into a per-cell 5x5
// block (roe_flux3d.h::computeJacobianDiag / _f). For wall faces the whole
// block is replaced by the explicit wall-pressure-flux linearization; qr is
// otherwise unused in that branch, so callers may safely pass qr=ql there.
// -----------------------------------------------------------------------
template<typename T>
PORTABLE_FUNCTION inline void jacobian_diag(
    T ql1, T ql2, T ql3, T ql4, T ql5,
    T qr1, T qr2, T qr3, T qr4, T qr5,
    T nxd, T nyd, T nzd, int faceID, T* lmatout, T scaling)
{
    const T gm1 = T(GM1);
    T area = sqrt(nxd*nxd+nyd*nyd+nzd*nzd);
    T nx=nxd/area, ny=nyd/area, nz=nzd/area;

    T rol=ql1, ul=ql2/ql1, vl=ql3/ql1, wl=ql4/ql1;
    T pl = gm1*( ql5 - T(0.5)*rol*(ul*ul+vl*vl+wl*wl) );
    T umag2 = ul*ul+vl*vl+wl*wl;

    T ror=qr1, ur=qr2/qr1, vr=qr3/qr1, wr=qr4/qr1;
    T pr = gm1*( qr5 - T(0.5)*ror*(ur*ur+vr*vr+wr*wr) );
    T hr = (qr5+pr)/ror;

    T dp = pr - pl;

    T uconr = ur*nx+vr*ny+wr*nz;
    T uconl = ul*nx+vl*ny+wl*nz;

    T dro_dql[5]  = {T(1),T(0),T(0),T(0),T(0)};
    T du_dql[5]   = {-ul/rol, T(1)/rol, T(0),T(0),T(0)};
    T dv_dql[5]   = {-vl/rol, T(0), T(1)/rol, T(0),T(0)};
    T dw_dql[5]   = {-wl/rol, T(0),T(0), T(1)/rol, T(0)};
    T dp_dql[5]   = { T(0.5)*gm1*(ul*ul+vl*vl+wl*wl), -gm1*ul, -gm1*vl, -gm1*wl, gm1 };
    T dq5_dql[5]  = {T(0),T(0),T(0),T(0),T(1)};

    T dh_dql[5];
    for (int i=0;i<5;++i)
        dh_dql[i] = -(ql5+pl)*dro_dql[i]/rol/rol + (T(1)/rol)*(dq5_dql[i]+dp_dql[i]);

    T ducon_dql[5] = { -uconl/rol, nx/rol, ny/rol, nz/rol, T(0) };

    T fact = sqrt(ror/rol);
    T A = T(1)/(T(1)+fact);
    T B = fact/(T(1)+fact);

    T robar = rol*fact;
    T ubar = ul*A + ur*B;
    T vbar = vl*A + vr*B;
    T wbar = wl*A + wr*B;
    T hl = (ql5+pl)/rol;
    T hbar = hl*A + hr*B;
    T cbar = gm1*(hbar - T(0.5)*(ubar*ubar+vbar*vbar+wbar*wbar));
    cbar = sqrt(cbar);
    T uconbar = ubar*nx+vbar*ny+wbar*nz;

    T eig1 = fabs(uconbar);
    T eig2 = fabs(uconbar+cbar);
    T eig3 = fabs(uconbar-cbar);

    T dfact_dql[5], dA_dql[5], dB_dql[5];
    T drobar_dql[5], dubar_dql[5], dvbar_dql[5], dwbar_dql[5];
    T dhbar_dql[5], duconbar_dql[5], dcbar_dql[5];
    T deig1_dql[5], deig2_dql[5], deig3_dql[5];
    T dterm1_dql[5], dterm2_dql[5];
    T ddel1_dql[5], ddel2_dql[5];

    T term1 = -eig1 + T(0.5)*(eig2+eig3);
    T term2 = T(0.5)*(eig2-eig3);
    T del1 = term1*dp/cbar/cbar + term2*robar*(uconr-uconl)/cbar;
    T del2 = term1*(uconr-uconl)*robar + term2*dp/cbar;

    for (int i=0;i<5;++i) {
        dfact_dql[i] = (T(0.5)/fact)*(-ror/rol/rol)*dro_dql[i];
        dA_dql[i] = -dfact_dql[i]/(T(1)+fact)/(T(1)+fact);
        dB_dql[i] =  dfact_dql[i]/(T(1)+fact)/(T(1)+fact);

        drobar_dql[i] = dro_dql[i]*fact + rol*dfact_dql[i];
        dubar_dql[i] = du_dql[i]*A + ul*dA_dql[i] + ur*dB_dql[i];
        dvbar_dql[i] = dv_dql[i]*A + vl*dA_dql[i] + vr*dB_dql[i];
        dwbar_dql[i] = dw_dql[i]*A + wl*dA_dql[i] + wr*dB_dql[i];
        dhbar_dql[i] = dh_dql[i]*A + hl*dA_dql[i] + hr*dB_dql[i];

        dcbar_dql[i] = gm1*(dhbar_dql[i]-ubar*dubar_dql[i]-vbar*dvbar_dql[i]-wbar*dwbar_dql[i]);
        dcbar_dql[i] = dcbar_dql[i]*T(0.5)/cbar;

        duconbar_dql[i] = dubar_dql[i]*nx + dvbar_dql[i]*ny + dwbar_dql[i]*nz;

        deig1_dql[i] = (uconbar>=T(0)) ?  duconbar_dql[i] : -duconbar_dql[i];
        deig2_dql[i] = ((uconbar+cbar)>=T(0)) ?  (duconbar_dql[i]+dcbar_dql[i]) : -(duconbar_dql[i]+dcbar_dql[i]);
        deig3_dql[i] = ((uconbar-cbar)>=T(0)) ?  (duconbar_dql[i]-dcbar_dql[i]) : -(duconbar_dql[i]-dcbar_dql[i]);

        dterm1_dql[i] = -deig1_dql[i] + T(0.5)*(deig2_dql[i]+deig3_dql[i]);
        dterm2_dql[i] =  T(0.5)*(deig2_dql[i]-deig3_dql[i]);

        ddel1_dql[i] = dterm1_dql[i]*dp/cbar/cbar - term1*dp_dql[i]/cbar/cbar
                       - T(2)*term1*dp*dcbar_dql[i]/cbar/cbar/cbar;
        ddel1_dql[i] += dterm2_dql[i]*robar*(uconr-uconl)/cbar + term2*drobar_dql[i]*(uconr-uconl)/cbar
                        - term2*robar*ducon_dql[i]/cbar - dcbar_dql[i]*term2*robar*(uconr-uconl)/cbar/cbar;

        ddel2_dql[i] = dterm1_dql[i]*(uconr-uconl)*robar - term1*ducon_dql[i]*robar
                       + term1*(uconr-uconl)*drobar_dql[i];
        ddel2_dql[i] += dterm2_dql[i]*dp/cbar - term2*dp_dql[i]/cbar - dcbar_dql[i]*term2*dp/cbar/cbar;
    }

    T lmat[5][5], lmat1[5][5];
    for (int i=0;i<5;++i) for (int j=0;j<5;++j) lmat[i][j] = (i==j) ? -eig1 : T(0);

    for (int i=0;i<5;++i) {
        lmat[0][i] += ddel1_dql[i];
        lmat[1][i] += ddel1_dql[i]*ubar + ddel2_dql[i]*nx;
        lmat[2][i] += ddel1_dql[i]*vbar + ddel2_dql[i]*ny;
        lmat[3][i] += ddel1_dql[i]*wbar + ddel2_dql[i]*nz;
        lmat[4][i] += ddel1_dql[i]*hbar + ddel2_dql[i]*uconbar;
    }
    for (int j=0;j<5;++j) {
        lmat[0][j] += (qr1-ql1)*deig1_dql[j];
        lmat[1][j] += (qr2-ql2)*deig1_dql[j];
        lmat[2][j] += (qr3-ql3)*deig1_dql[j];
        lmat[3][j] += (qr4-ql4)*deig1_dql[j];
        lmat[4][j] += (qr5-ql5)*deig1_dql[j];
    }
    for (int j=0;j<5;++j) {
        lmat[1][j] += del1*dubar_dql[j];
        lmat[2][j] += del1*dvbar_dql[j];
        lmat[3][j] += del1*dwbar_dql[j];
        lmat[4][j] += del1*dhbar_dql[j] + del2*duconbar_dql[j];
    }

    // native (central) flux Jacobian d(F_L)/dql
    for (int j=0;j<5;++j) {
        lmat1[0][j] = dro_dql[j]*uconl + rol*ducon_dql[j];
        lmat1[1][j] = dro_dql[j]*uconl*ul + rol*ducon_dql[j]*ul + rol*uconl*du_dql[j] + nx*dp_dql[j];
        lmat1[2][j] = dro_dql[j]*uconl*vl + rol*ducon_dql[j]*vl + rol*uconl*dv_dql[j] + ny*dp_dql[j];
        lmat1[3][j] = dro_dql[j]*uconl*wl + rol*ducon_dql[j]*wl + rol*uconl*dw_dql[j] + nz*dp_dql[j];
        lmat1[4][j] = (dq5_dql[j]+dp_dql[j])*uconl + (ql5+pl)*ducon_dql[j];
    }

    if (faceID == -2) {
        for (int n=0;n<5;++n) { lmat[0][n]=T(0); lmat[4][n]=T(0); }
        lmat[1][0]=gm1*T(0.5)-umag2*nx; lmat[1][1]=-gm1*ul*nx; lmat[1][2]=-gm1*vl*nx; lmat[1][3]=-gm1*wl*nx; lmat[1][4]=gm1*nx;
        lmat[2][0]=gm1*T(0.5)*umag2*ny; lmat[2][1]=-gm1*ul*ny; lmat[2][2]=-gm1*vl*ny; lmat[2][3]=-gm1*wl*ny; lmat[2][4]=gm1*ny;
        lmat[3][0]=gm1*T(0.5)*umag2*nz; lmat[3][1]=-gm1*ul*nz; lmat[3][2]=-gm1*vl*nz; lmat[3][3]=-gm1*wl*nz; lmat[3][4]=gm1*nz;
        for (int i=0;i<5;++i) for (int j=0;j<5;++j) lmat[i][j] *= area;
    } else {
        for (int i=0;i<5;++i) for (int j=0;j<5;++j) lmat[i][j] = T(0.5)*(lmat1[i][j]-lmat[i][j])*area;
    }

    for (int i=0;i<5;++i) for (int j=0;j<5;++j) lmatout[i*5+j] += lmat[i][j]*scaling;
}

// =========================================================================
// Mesh construction (host-only, one-time setup -- mirrors fvsand's
// StrandMesh, which builds this same prism-extrusion mesh via a Fortran
// boundary/graph pass; here the triangle-edge adjacency is built directly
// since it's a closed 2-manifold surface).
// =========================================================================
struct SurfMesh {
    int n = 0, nt = 0;
    std::vector<double> x;   // n*3
    std::vector<int> tri;    // nt*3, 0-based
};

static bool read_tri(const char* fname, SurfMesh& s)
{
    FILE* fp = std::fopen(fname, "r");
    if (!fp) return false;
    if (std::fscanf(fp, "%d %d", &s.n, &s.nt) != 2) { std::fclose(fp); return false; }
    s.x.resize(3*s.n);
    for (int i = 0; i < s.n; ++i)
        std::fscanf(fp, "%lf %lf %lf", &s.x[3*i], &s.x[3*i+1], &s.x[3*i+2]);
    s.tri.resize(3*s.nt);
    for (int i = 0; i < s.nt; ++i) {
        int a,b,c;
        std::fscanf(fp, "%d %d %d", &a, &b, &c);
        s.tri[3*i]=a-1; s.tri[3*i+1]=b-1; s.tri[3*i+2]=c-1;
    }
    std::fclose(fp);
    return true;
}

// tri2tri[3*t+e] = triangle across edge e=(v_e, v_{(e+1)%3}) of triangle t.
static std::vector<int> build_tri_adjacency(const SurfMesh& s)
{
    std::vector<int> tri2tri(3*s.nt, -1);
    std::map<std::pair<int,int>, std::vector<int>> edge2half;
    for (int t = 0; t < s.nt; ++t)
        for (int e = 0; e < 3; ++e) {
            int a = s.tri[3*t+e], b = s.tri[3*t+(e+1)%3];
            edge2half[{std::min(a,b), std::max(a,b)}].push_back(3*t+e);
        }
    for (auto& kv : edge2half) {
        if (kv.second.size() != 2) {
            std::fprintf(stderr, "error: surface mesh has a non-manifold/open edge "
                                  "(expected a closed surface)\n");
            std::exit(1);
        }
        int h0 = kv.second[0], h1 = kv.second[1];
        tri2tri[h0] = h1/3;
        tri2tri[h1] = h0/3;
    }
    return tri2tri;
}

static void cross3(const double* A, const double* B, double* r)
{
    r[0]=A[1]*B[2]-A[2]*B[1];
    r[1]=A[2]*B[0]-A[0]*B[2];
    r[2]=A[0]*B[1]-A[1]*B[0];
}
static void normalize3(double* v)
{
    double m = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    if (m > 0) { v[0]/=m; v[1]/=m; v[2]/=m; }
}

struct PrismMesh {
    int nnodes = 0, ncells = 0;
    std::vector<double> x;         // nnodes*3
    std::vector<int> cell2node;    // ncells*6
    std::vector<int> cell2cell;    // ncells*5  (-2 wall, -3 farfield, else >=0 neighbor)
};

// Extrudes `surf` into `nlevels` layers of triangular prisms along the
// (recomputed, per-level) vertex normal, exactly as StrandMesh::StrandMesh
// does. cell2cell face order per prism matches metric_functions.h's
// prism face table: {bottom, side(v0,v1), side(v1,v2), side(v2,v0), top}.
static PrismMesh build_prism_mesh(const SurfMesh& surf, double ds, double stretch, int nlevels)
{
    PrismMesh m;
    m.nnodes = surf.n * (nlevels+1);
    m.ncells = surf.nt * nlevels;
    m.x.resize(3*m.nnodes);
    m.cell2node.resize(6*m.ncells);

    std::vector<double> xsurf = surf.x;
    std::vector<double> vnorm(3*surf.n);

    for (int i = 0; i < surf.n; ++i)
        for (int j = 0; j < 3; ++j) m.x[3*i+j] = surf.x[3*i+j];

    int node_off = 0;
    for (int l = 0; l < nlevels; ++l) {
        std::fill(vnorm.begin(), vnorm.end(), 0.0);
        for (int t = 0; t < surf.nt; ++t) {
            int v0=surf.tri[3*t], v1=surf.tri[3*t+1], v2=surf.tri[3*t+2];
            double V1[3], V2[3], n[3];
            for (int j=0;j<3;++j) { V1[j]=xsurf[3*v1+j]-xsurf[3*v0+j]; V2[j]=xsurf[3*v2+j]-xsurf[3*v0+j]; }
            cross3(V1, V2, n);
            normalize3(n);
            for (int j=0;j<3;++j) { vnorm[3*v0+j]+=n[j]; vnorm[3*v1+j]+=n[j]; vnorm[3*v2+j]+=n[j]; }
        }
        int new_base = surf.n*(l+1);
        for (int i = 0; i < surf.n; ++i) {
            normalize3(&vnorm[3*i]);
            for (int j=0;j<3;++j) {
                double xp = xsurf[3*i+j] + vnorm[3*i+j]*ds;
                m.x[3*(new_base+i)+j] = xp;
                xsurf[3*i+j] = xp;
            }
        }
        for (int t = 0; t < surf.nt; ++t) {
            int k = l*surf.nt + t;
            for (int n_ = 0; n_ < 3; ++n_) {
                m.cell2node[6*k+n_]   = surf.tri[3*t+n_] + node_off;
                m.cell2node[6*k+n_+3] = m.cell2node[6*k+n_] + surf.n;
            }
        }
        node_off += surf.n;
        ds *= stretch;
    }

    std::vector<int> tri2tri = build_tri_adjacency(surf);
    m.cell2cell.assign(5*m.ncells, -1);
    for (int l = 0; l < nlevels; ++l)
        for (int t = 0; t < surf.nt; ++t) {
            int i = l*surf.nt + t;
            m.cell2cell[5*i+0] = (l == 0)          ? -2 : (l-1)*surf.nt + t;
            m.cell2cell[5*i+4] = (l == nlevels-1)  ? -3 : (l+1)*surf.nt + t;
            for (int e = 0; e < 3; ++e)
                m.cell2cell[5*i+1+e] = l*surf.nt + tri2tri[3*t+e];
        }
    return m;
}

// =========================================================================
// Solver
// =========================================================================
static constexpr int NF = 5; // Euler equations in 3D: rho, rho*u, rho*v, rho*w, E

PORTABLE_FUNCTION inline double scalar_triple(const double* a, const double* b, const double* c)
{
    return a[0]*b[1]*c[2] - a[0]*b[2]*c[1] + a[1]*b[2]*c[0]
         - a[1]*b[0]*c[2] + a[2]*b[0]*c[1] - a[2]*b[1]*c[0];
}

// Cell normals (5 faces * 3 comps, un-normalized, area-weighted; pointing
// into the cell) and volumes for triangular prisms
// (metric_functions.h::cell_normals_volume specialized to a single cell
// type). Matches its Gauss-divergence formula bit for bit.
static void compute_normals_volume(const int* cell2node, const double* x, int ncells,
                                    double* normals, double* volume)
{
    parallel_for("normals_volume", ncells, DEVICE_LAMBDA(int i) {
        const int nv[5]      = {3,4,4,4,3};
        const int fc[5][4]   = {{0,1,2,2},{0,3,4,1},{1,4,5,2},{0,2,5,3},{3,5,4,4}};
        int vtx[6];
        for (int j=0;j<6;++j) vtx[j] = cell2node[6*i+j];

        double vol = 0.0;
        for (int f = 0; f < 5; ++f) {
            double xf[12];
            for (int p = 0; p < nv[f]; ++p) {
                int v = vtx[fc[f][p]];
                xf[3*p]=x[3*v]; xf[3*p+1]=x[3*v+1]; xf[3*p+2]=x[3*v+2];
            }
            double* norm = normals + 15*i + 3*f;
            norm[0]=norm[1]=norm[2]=0.0;
            double vscal = 1.0/(nv[f]-2);
            for (int v0 = 0; v0 < nv[f]; v0 += 3)
                for (int p = 0; p < nv[f]-2; ++p) {
                    int p1=(v0+p+1)%4, p2=(v0+p+2)%4;
                    double A[3], B[3];
                    A[0]=xf[3*p1]-xf[3*v0]; A[1]=xf[3*p1+1]-xf[3*v0+1]; A[2]=xf[3*p1+2]-xf[3*v0+2];
                    B[0]=xf[3*p2]-xf[3*v0]; B[1]=xf[3*p2+1]-xf[3*v0+1]; B[2]=xf[3*p2+2]-xf[3*v0+2];
                    norm[0] += (B[1]*A[2]-A[1]*B[2]);
                    norm[1] += (B[2]*A[0]-A[2]*B[0]);
                    norm[2] += (B[0]*A[1]-A[0]*B[1]);
                    vol -= vscal*0.5*scalar_triple(&xf[3*v0], &xf[3*p1], &xf[3*p2]);
                }
            norm[0]*=vscal; norm[1]*=vscal; norm[2]*=vscal;
        }
        volume[i] = vol/3.0;
    });
    device_fence();
}

// restype=0 cell-based residual (solver_functions.h::computeResidual).
//
// `qinf` here must be the *conservative* freestream state (LocalMesh.C
// passes qinf_d, not the raw primitive flovar_d, into computeResidual --
// using the primitive array directly for the farfield qr would be
// dimensionally wrong, e.g. plugging pressure straight in for energy).
static void compute_residual(const double* q, const double* normals, const double* volume,
                              const double* qinf, const int* cell2cell, int ncells,
                              double* res)
{
    parallel_for("residual", ncells, DEVICE_LAMBDA(int idx) {
        double acc[NF] = {0,0,0,0,0};
        double ql[NF], qr[NF];
        for (int n=0;n<NF;++n) ql[n] = q[NF*idx+n];
        for (int f = 0; f < 5; ++f) {
            const double* norm = normals + 15*idx + 3*f;
            int idxn = cell2cell[5*idx+f];
            for (int n=0;n<NF;++n) qr[n] = ql[n]; // safe default for wall (unused there)
            if (idxn > -1) for (int n=0;n<NF;++n) qr[n] = q[NF*idxn+n];
            else if (idxn == -3) for (int n=0;n<NF;++n) qr[n] = qinf[n];

            double d1,d2,d3,d4,d5;
            roe_flux(d1,d2,d3,d4,d5,
                     ql[0],ql[1],ql[2],ql[3],ql[4],
                     qr[0],qr[1],qr[2],qr[3],qr[4],
                     norm[0],norm[1],norm[2], idxn);
            acc[0]-=d1; acc[1]-=d2; acc[2]-=d3; acc[3]-=d4; acc[4]-=d5;
        }
        double vinv = 1.0/volume[idx];
        for (int n=0;n<NF;++n) res[NF*idx+n] = acc[n]*vinv;
    });
    device_fence();
}

// Once per implicit step: build and store only the diagonal 5x5 Jacobian
// block per cell (istoreJac in {4,5}, T=double/float respectively).
template<typename T>
static void fill_diag_jacobian(const double* q, const double* normals, const double* volume,
                                const int* cell2cell, const double* qinf, int ncells,
                                double dt, T* Dall)
{
    parallel_for("fill_diag_jacobian", ncells, DEVICE_LAMBDA(int idx) {
        T* D = Dall + 25*idx;
        for (int n=0;n<NF;++n)
            for (int m=0;m<NF;++m)
                D[n*NF+m] = (n==m) ? T(1.0/dt) : T(0);

        T ql[NF], qr[NF];
        for (int n=0;n<NF;++n) ql[n] = (T)q[NF*idx+n];
        T scaling = T(1)/(T)volume[idx];

        for (int f = 0; f < 5; ++f) {
            const double* norm = normals + 15*idx + 3*f;
            int idxn = cell2cell[5*idx+f];
            for (int n=0;n<NF;++n) qr[n] = ql[n];
            if (idxn > -1) for (int n=0;n<NF;++n) qr[n] = (T)q[NF*idxn+n];
            else if (idxn == -3) for (int n=0;n<NF;++n) qr[n] = (T)qinf[n];

            jacobian_diag<T>(ql[0],ql[1],ql[2],ql[3],ql[4],
                              qr[0],qr[1],qr[2],qr[3],qr[4],
                              (T)norm[0],(T)norm[1],(T)norm[2], idxn, D, scaling);
        }
    });
    device_fence();
}

// One block-Jacobi sweep: dqupdate = D^-1 * (res - offdiag_MVP(dq)), the
// off-diagonal term applied matrix-free via roe_flux_jvp_right
// (jacobiSweep4/5).
template<typename T>
static void jacobi_sweep(const double* q, const double* res, const double* dq,
                          const double* normals, const double* volume,
                          const T* Dall, const double* qinf, const int* cell2cell,
                          int ncells, double dt, double* dqupdate)
{
    parallel_for("jacobi_sweep", ncells, DEVICE_LAMBDA(int idx) {
        T ql[NF], qr[NF], dqn[NF];
        T B[NF];
        for (int n=0;n<NF;++n) B[n] = (T)res[NF*idx+n];
        for (int n=0;n<NF;++n) ql[n] = (T)q[NF*idx+n];
        T scaling = T(1)/(T)volume[idx];

        for (int f = 0; f < 5; ++f) {
            const double* norm = normals + 15*idx + 3*f;
            int idxn = cell2cell[5*idx+f];
            for (int n=0;n<NF;++n) qr[n] = ql[n];
            if (idxn > -1) for (int n=0;n<NF;++n) qr[n] = (T)q[NF*idxn+n];
            else if (idxn == -3) for (int n=0;n<NF;++n) qr[n] = (T)qinf[n];

            for (int n=0;n<NF;++n) dqn[n] = (idxn > -1) ? (T)dq[NF*idxn+n] : T(0);

            roe_flux_jvp_right<T>(B[0],B[1],B[2],B[3],B[4],
                                   ql[0],ql[1],ql[2],ql[3],ql[4],
                                   qr[0],qr[1],qr[2],qr[3],qr[4],
                                   dqn[0],dqn[1],dqn[2],dqn[3],dqn[4],
                                   (T)norm[0],(T)norm[1],(T)norm[2], idxn, scaling);
        }
        T dqtemp[NF];
        invert_mat5<T>(Dall+25*idx, B, dqtemp);
        for (int n=0;n<NF;++n) dqupdate[NF*idx+n] = (double)dqtemp[n];
    });
    device_fence();
}

static double residual_norm(const double* res, int ncells)
{
    double s = parallel_reduce_sum("resnorm", NF*ncells, DEVICE_LAMBDA(int i) { return res[i]*res[i]; });
    return sqrt(s/(NF*ncells));
}

// Runs `nsteps` implicit steps of the istoreJac={4,5}/restype=0 scheme with
// Jacobian scalar type T (float => istoreJac=5, double => istoreJac=4), and
// returns the final residual norm and elapsed time.
template<typename T>
static double run(const int* cell2cell_d, const double* normals_d, const double* volume_d,
                   const double* flovar_d, const double* qinf_d, int ncells, double dt, int nsweep,
                   int nsteps, int nsave, const char* label, double* elapsed_out)
{
    double* q  = portable_alloc<double>(ncells*NF, DEVICE_MEM);
    double* res= portable_alloc<double>(ncells*NF, DEVICE_MEM);
    double* dq = portable_alloc<double>(ncells*NF, DEVICE_MEM);
    double* dqupdate = portable_alloc<double>(ncells*NF, DEVICE_MEM);
    T*      Dall = portable_alloc<T>(ncells*25, DEVICE_MEM);

    parallel_for("init_q", ncells, DEVICE_LAMBDA(int idx) {
        double q0[NF];
        q0[0]=flovar_d[0];
        q0[1]=flovar_d[0]*flovar_d[1];
        q0[2]=flovar_d[0]*flovar_d[2];
        q0[3]=flovar_d[0]*flovar_d[3];
        q0[4]=flovar_d[4]/GM1 + 0.5*(q0[1]*q0[1]+q0[2]*q0[2]+q0[3]*q0[3])/q0[0];
        for (int n=0;n<NF;++n) { q[NF*idx+n]=q0[n]; dq[NF*idx+n]=0.0; }
    });
    device_fence();

    auto t0 = std::chrono::steady_clock::now();
    double rnorm = 0.0;

    for (int iter = 0; iter < nsteps; ++iter) {
        compute_residual(q, normals_d, volume_d, qinf_d, cell2cell_d, ncells, res);

        fill_diag_jacobian<T>(q, normals_d, volume_d, cell2cell_d, qinf_d, ncells, dt, Dall);

        parallel_for("zero_dq", ncells*NF, DEVICE_LAMBDA(int i) { dq[i] = 0.0; });
        device_fence();

        for (int m = 0; m < nsweep; ++m) {
            jacobi_sweep<T>(q, res, dq, normals_d, volume_d, Dall, qinf_d, cell2cell_d,
                             ncells, dt, dqupdate);
            parallel_for("copy_dq", ncells*NF, DEVICE_LAMBDA(int i) { dq[i] = dqupdate[i]; });
            device_fence();
        }

        parallel_for("update_q", ncells*NF, DEVICE_LAMBDA(int i) { q[i] = q[i] + dq[i]; });
        device_fence();

        if ((iter+1) % nsave == 0 || iter == 0) {
            rnorm = residual_norm(res, ncells);
            std::printf("[%s] iter:%6d  ||R||=%16.8e\n", label, iter+1, rnorm);
        }
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    if (elapsed_out) *elapsed_out = elapsed;

    portable_free(q, DEVICE_MEM);
    portable_free(res, DEVICE_MEM);
    portable_free(dq, DEVICE_MEM);
    portable_free(dqupdate, DEVICE_MEM);
    portable_free(Dall, DEVICE_MEM);

    return rnorm;
}

static void usage(const char* prog)
{
    std::fprintf(stderr,
        "usage: %s [mesh.tri] [nlevels] [nsteps] [nsave] [dt] [nsweep] [--compare]\n"
        "  mesh.tri  surface mesh to extrude into prisms   (default: coarse.tri, bundled alongside this example)\n"
        "  nlevels   number of radial extrusion layers     (default: 12)\n"
        "  nsteps    number of implicit time steps         (default: 150)\n"
        "  nsave     print residual every nsave steps       (default: 30)\n"
        "  dt        implicit time step                    (default: 0.005)\n"
        "  nsweep    block-Jacobi sweeps per step           (default: 4)\n"
        "  --compare also run the double-precision diagonal variant for comparison\n"
        "\n"
        "Note: dt/nsweep here are chosen conservatively so the single-precision\n"
        "diagonal storage stays stable on this coarse a mesh -- pushing dt up on\n"
        "this smaller mesh exposes the single-precision variant's reduced\n"
        "stability margin (try --compare with a larger dt, e.g. 0.02, and watch\n"
        "the single-precision run diverge while the double-precision one keeps\n"
        "converging).\n"
        "(default mesh path is relative to the repo root)\n",
        prog);
}

int main(int argc, char** argv)
{
    const char* meshfile = "examples/unstructured_fv_cfd_solver/coarse.tri";
    int nlevels = 12;
    int nsteps  = 150;
    int nsave   = 30;
    double dt   = 0.005;
    int nsweep  = 4;
    bool compare = false;

    std::vector<const char*> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--compare") == 0) compare = true;
        else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else pos.push_back(argv[i]);
    }
    if (pos.size() > 0) meshfile = pos[0];
    if (pos.size() > 1) nlevels  = std::atoi(pos[1]);
    if (pos.size() > 2) nsteps   = std::atoi(pos[2]);
    if (pos.size() > 3) nsave    = std::atoi(pos[3]);
    if (pos.size() > 4) dt       = std::atof(pos[4]);
    if (pos.size() > 5) nsweep   = std::atoi(pos[5]);

    // Surface-extrusion parameters (matching fvsand's own coarse-mesh case).
    const double dsmin   = 0.01;
    const double stretch = 1.1;
    const double flovar_h[NF] = { 1.0, 0.2, 0.0, 0.0, 1.0/1.4 }; // primitive: rho,u,v,w,p

    // Conservative freestream state used for the farfield BC (LocalMesh's
    // qinf_d, computed by init_q from flovar -- *not* the raw primitive
    // array itself, which would plug pressure straight in for energy).
    double qinf_h[NF];
    qinf_h[0] = flovar_h[0];
    qinf_h[1] = flovar_h[0]*flovar_h[1];
    qinf_h[2] = flovar_h[0]*flovar_h[2];
    qinf_h[3] = flovar_h[0]*flovar_h[3];
    qinf_h[4] = flovar_h[4]/GM1 + 0.5*(qinf_h[1]*qinf_h[1]+qinf_h[2]*qinf_h[2]+qinf_h[3]*qinf_h[3])/qinf_h[0];

    SurfMesh surf;
    if (!read_tri(meshfile, surf)) {
        std::fprintf(stderr, "error: could not open surface mesh '%s'\n\n", meshfile);
        usage(argv[0]);
        return 1;
    }
    PrismMesh mesh = build_prism_mesh(surf, dsmin, stretch, nlevels);
    const int ncells = mesh.ncells;

    int*    cell2node_d = portable_alloc<int>(6*ncells, DEVICE_MEM);
    int*    cell2cell_d = portable_alloc<int>(5*ncells, DEVICE_MEM);
    double* x_d         = portable_alloc<double>(3*mesh.nnodes, DEVICE_MEM);
    double* flovar_d    = portable_alloc<double>(NF, DEVICE_MEM);
    double* qinf_d      = portable_alloc<double>(NF, DEVICE_MEM);
    double* normals_d   = portable_alloc<double>(15*ncells, DEVICE_MEM);
    double* volume_d    = portable_alloc<double>(ncells, DEVICE_MEM);

    portable_memcpy(cell2node_d, mesh.cell2node.data(), sizeof(int)*6*ncells);
    portable_memcpy(cell2cell_d, mesh.cell2cell.data(), sizeof(int)*5*ncells);
    portable_memcpy(x_d, mesh.x.data(), sizeof(double)*3*mesh.nnodes);
    portable_memcpy(flovar_d, flovar_h, sizeof(double)*NF);
    portable_memcpy(qinf_d, qinf_h, sizeof(double)*NF);

    compute_normals_volume(cell2node_d, x_d, ncells, normals_d, volume_d);

    // Sanity check the extrusion produced a valid (positive-volume) mesh
    // before spending time on the solve -- mirrors metric_functions.h's own
    // check_conservation diagnostic.
    double vol_min = parallel_reduce_min("vol_check", ncells, volume_d);
    if (!(vol_min > 0.0)) {
        std::fprintf(stderr, "error: mesh has non-positive cell volume (min=%e) -- "
                              "check the input surface mesh is closed and consistently oriented\n", vol_min);
        return 1;
    }

    std::printf("[unstructured_fv_cfd_solver] backend=%s  surface: %d nodes / %d tris  "
                "volume mesh: %d nodes / %d prisms  dt=%.3f nsweep=%d\n",
                on_device() ? "GPU" : "CPU", surf.n, surf.nt, mesh.nnodes, ncells, dt, nsweep);

    double t_f32 = 0.0;
    double r_f32 = run<float>(cell2cell_d, normals_d, volume_d, flovar_d, qinf_d, ncells,
                              dt, nsweep, nsteps, nsave, "single-precision diagonal (float)", &t_f32);
    std::printf("[unstructured_fv_cfd_solver] single-precision run done: %d steps in %.4f s (%.3f us/cell/step)\n",
                nsteps, t_f32, 1e6*t_f32/((double)ncells*nsteps));

    bool ok = std::isfinite(r_f32);

    if (compare) {
        double t_f64 = 0.0;
        double r_f64 = run<double>(cell2cell_d, normals_d, volume_d, flovar_d, qinf_d, ncells,
                                   dt, nsweep, nsteps, nsave, "double-precision diagonal (double)", &t_f64);
        std::printf("[unstructured_fv_cfd_solver] double-precision run done: %d steps in %.4f s (%.3f us/cell/step)\n",
                    nsteps, t_f64, 1e6*t_f64/((double)ncells*nsteps));
        std::printf("[unstructured_fv_cfd_solver] compare: ||R||_f32=%.8e  ||R||_f64=%.8e  "
                    "time_f32/time_f64=%.3f\n", r_f32, r_f64, t_f32/t_f64);
        ok = ok && std::isfinite(r_f64);
    }

    portable_free(cell2node_d, DEVICE_MEM);
    portable_free(cell2cell_d, DEVICE_MEM);
    portable_free(x_d, DEVICE_MEM);
    portable_free(flovar_d, DEVICE_MEM);
    portable_free(qinf_d, DEVICE_MEM);
    portable_free(normals_d, DEVICE_MEM);
    portable_free(volume_d, DEVICE_MEM);

    return ok ? 0 : 1;
}
