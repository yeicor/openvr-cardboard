/* Native hot-path helpers for OpenVR Cardboard.
 *
 * This extension deliberately uses only the CPython buffer protocol and the C
 * math library: no NumPy C-API dependency is needed at build time.  Python
 * callers pass C-contiguous float64 NumPy arrays and receive freshly allocated
 * arrays where the Python contract requires them.  Unsupported buffers or
 * distortion models return ``NotImplemented`` so the Python implementations
 * remain the reference fallback.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PI 3.14159265358979323846
#define MAX_BUFS 32

typedef struct {
    Py_buffer view;
    int ok;
} Buf;

static void
buf_release(Buf *buf)
{
    if (buf->ok) {
        PyBuffer_Release(&buf->view);
        buf->ok = 0;
    }
}

static void
release_all(Buf *bufs, int nb)
{
    int i;
    for (i = 0; i < nb; i++) {
        buf_release(&bufs[i]);
    }
}

static int
buf_get(Buf *buf, PyObject *obj, int writable)
{
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const char *format;
    buf->ok = 0;
    if (writable) {
        flags |= PyBUF_WRITABLE;
    }
    if (PyObject_GetBuffer(obj, &buf->view, flags) != 0) {
        PyErr_Clear();
        return 0;
    }
    format = buf->view.format;
    if (format == NULL ||
        !(strcmp(format, "d") == 0 || strcmp(format, "=d") == 0 ||
          strcmp(format, "<d") == 0 || strcmp(format, "@d") == 0)) {
        PyBuffer_Release(&buf->view);
        return 0;
    }
    if (buf->view.len < 0) {
        PyBuffer_Release(&buf->view);
        return 0;
    }
    buf->ok = 1;
    return 1;
}

static double *
take_buf(Buf *bufs, int *nb, PyObject *obj, size_t count, int writable)
{
    Buf *buf;
    if (*nb >= MAX_BUFS) {
        return NULL;
    }
    buf = &bufs[*nb];
    if (!buf_get(buf, obj, writable)) {
        return NULL;
    }
    (*nb)++;
    if ((size_t)buf->view.len < count * sizeof(double)) {
        return NULL;
    }
    return (double *)buf->view.buf;
}

static PyObject *
unsupported(Buf *bufs, int nb)
{
    release_all(bufs, nb);
    PyErr_Clear();
    Py_RETURN_NOTIMPLEMENTED;
}

/* ------------------------------------------------------------------ */
/* Small scalar helpers                                                */
/* ------------------------------------------------------------------ */

static inline double
clamp_double(double value, double low, double high)
{
    return value < low ? low : (value > high ? high : value);
}

static inline double
hypot3(double x, double y, double z)
{
    return sqrt(x * x + y * y + z * z);
}

static void
normalize_quat_inplace(const double *src, double *dst)
{
    double x = src[0], y = src[1], z = src[2], w = src[3];
    double length = sqrt(x * x + y * y + z * z + w * w);
    if (!isfinite(length) || length < 1e-12) {
        dst[0] = 0.0;
        dst[1] = 0.0;
        dst[2] = 0.0;
        dst[3] = 1.0;
        return;
    }
    {
        double inv = 1.0 / length;
        dst[0] = x * inv;
        dst[1] = y * inv;
        dst[2] = z * inv;
        dst[3] = w * inv;
    }
}

/* q = a * b, same Hamilton convention as mathutil.multiply. */
static void
quat_multiply(const double *a, const double *b, double *out)
{
    double ax = a[0], ay = a[1], az = a[2], aw = a[3];
    double bx = b[0], by = b[1], bz = b[2], bw = b[3];
    out[0] = aw * bx + ax * bw + ay * bz - az * by;
    out[1] = aw * by - ax * bz + ay * bw + az * bx;
    out[2] = aw * bz + ax * by - ay * bx + az * bw;
    out[3] = aw * bw - ax * bx - ay * by - az * bz;
}

/* Rotate v by quaternion q, normalizing q first like mathutil.rotate. */
static void
quat_rotate(const double *q_in, const double *v, double *out)
{
    double q[4];
    double qx, qy, qz, qw, vx = v[0], vy = v[1], vz = v[2];
    double tx, ty, tz;
    normalize_quat_inplace(q_in, q);
    qx = q[0];
    qy = q[1];
    qz = q[2];
    qw = q[3];
    tx = 2.0 * (qy * vz - qz * vy);
    ty = 2.0 * (qz * vx - qx * vz);
    tz = 2.0 * (qx * vy - qy * vx);
    out[0] = vx + qw * tx + (qy * tz - qz * ty);
    out[1] = vy + qw * ty + (qz * tx - qx * tz);
    out[2] = vz + qw * tz + (qx * ty - qy * tx);
}

static void
quat_from_rotvec(const double *r, double *out)
{
    double angle = hypot3(r[0], r[1], r[2]);
    if (angle < 1e-12) {
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = 0.0;
        out[3] = 1.0;
        return;
    }
    {
        double half = 0.5 * angle;
        double scale = sin(half) / angle;
        out[0] = r[0] * scale;
        out[1] = r[1] * scale;
        out[2] = r[2] * scale;
        out[3] = cos(half);
    }
}

static void
quat_to_rotvec(const double *q, double *out)
{
    double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    double length = sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (!isfinite(length) || length < 1e-12) {
        out[0] = out[1] = out[2] = 0.0;
        return;
    }
    {
        double inv = 1.0 / length;
        double w, angle, s, scale;
        qx *= inv;
        qy *= inv;
        qz *= inv;
        qw *= inv;
        if (qw < 0.0) {
            qx = -qx;
            qy = -qy;
            qz = -qz;
            qw = -qw;
        }
        w = clamp_double(qw, -1.0, 1.0);
        angle = 2.0 * acos(w);
        s = sqrt(fmax(0.0, 1.0 - w * w));
        if (s < 1e-8) {
            out[0] = out[1] = out[2] = 0.0;
            return;
        }
        scale = angle / s;
        out[0] = qx * scale;
        out[1] = qy * scale;
        out[2] = qz * scale;
    }
}

static void
rotation_matrix_from_rotvec(const double *rvec, double *R)
{
    double x = rvec[0], y = rvec[1], z = rvec[2];
    double theta = sqrt(x * x + y * y + z * z);
    if (theta < 1e-12) {
        R[0] = 1.0; R[1] = 0.0; R[2] = 0.0;
        R[3] = 0.0; R[4] = 1.0; R[5] = 0.0;
        R[6] = 0.0; R[7] = 0.0; R[8] = 1.0;
        return;
    }
    {
        double a = x / theta, b = y / theta, c = z / theta;
        double ct = cos(theta), st = sin(theta), omc = 1.0 - ct;
        R[0] = ct + a * a * omc;
        R[1] = a * b * omc - c * st;
        R[2] = a * c * omc + b * st;
        R[3] = b * a * omc + c * st;
        R[4] = ct + b * b * omc;
        R[5] = b * c * omc - a * st;
        R[6] = c * a * omc - b * st;
        R[7] = c * b * omc + a * st;
        R[8] = ct + c * c * omc;
    }
}

static int
sigma3_finite(const double *cov, int stride, int offset)
{
    int i, j;
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            if (!isfinite(cov[(offset + i) * stride + offset + j])) {
                return 0;
            }
        }
    }
    return 1;
}

static double
safe_sigma_stride(const double *cov, int stride, int offset)
{
    double a = cov[(offset + 0) * stride + offset + 0];
    double b = cov[(offset + 1) * stride + offset + 1];
    double c = cov[(offset + 2) * stride + offset + 2];
    double d = 0.5 * (cov[(offset + 0) * stride + offset + 1] +
                      cov[(offset + 1) * stride + offset + 0]);
    double e = 0.5 * (cov[(offset + 0) * stride + offset + 2] +
                      cov[(offset + 2) * stride + offset + 0]);
    double f = 0.5 * (cov[(offset + 1) * stride + offset + 2] +
                      cov[(offset + 2) * stride + offset + 1]);
    double mean = (a + b + c) / 3.0;
    double p1 = d * d + e * e + f * f;
    double p2 = (a - mean) * (a - mean) + (b - mean) * (b - mean) +
                (c - mean) * (c - mean) + 2.0 * p1;
    double p = sqrt(fmax(0.0, p2 / 6.0));
    if (p < 1e-30) {
        return sqrt(fmax(0.0, fmax(a, fmax(b, c))));
    }
    {
        double inv_p = 1.0 / p;
        double b00 = (a - mean) * inv_p;
        double b11 = (b - mean) * inv_p;
        double b22 = (c - mean) * inv_p;
        double b01 = d * inv_p;
        double b02 = e * inv_p;
        double b12 = f * inv_p;
        double det = b00 * (b11 * b22 - b12 * b12) -
                     b01 * (b01 * b22 - b12 * b02) +
                     b02 * (b01 * b12 - b11 * b02);
        double r = clamp_double(det * 0.5, -1.0, 1.0);
        double phi = acos(r) / 3.0;
        double largest = mean + 2.0 * p * cos(phi);
        return sqrt(fmax(0.0, largest));
    }
}

/* ------------------------------------------------------------------ */
/* Covariance stabilisation                                            */
/* ------------------------------------------------------------------ */

static int
cholesky_ok12(const double *cov)
{
    double L[144];
    int i, j, k;
    for (i = 0; i < 12; i++) {
        for (j = 0; j <= i; j++) {
            double sum = cov[i * 12 + j];
            for (k = 0; k < j; k++) {
                sum -= L[i * 12 + k] * L[j * 12 + k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !isfinite(sum)) {
                    return 0;
                }
                L[i * 12 + j] = sqrt(sum);
            } else {
                double d = L[j * 12 + j];
                if (!(d > 0.0) || !isfinite(d)) {
                    return 0;
                }
                L[i * 12 + j] = sum / d;
            }
        }
    }
    return 1;
}

static void
jacobi_eigen12(const double *matrix, double *values, double *vectors)
{
    double a[144];
    int i, j, sweep;
    memcpy(a, matrix, sizeof(a));
    for (i = 0; i < 144; i++) {
        vectors[i] = 0.0;
    }
    for (i = 0; i < 12; i++) {
        vectors[i * 12 + i] = 1.0;
    }
    for (sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (i = 0; i < 12; i++) {
            for (j = i + 1; j < 12; j++) {
                double v = a[i * 12 + j];
                off += v * v;
            }
        }
        if (off < 1e-30) {
            break;
        }
        for (i = 0; i < 12; i++) {
            double scale = 0.0;
            for (j = 0; j < 12; j++) {
                double v = fabs(a[i * 12 + j]);
                if (v > scale) {
                    scale = v;
                }
            }
            if (scale < 1e-300) {
                continue;
            }
            for (j = i + 1; j < 12; j++) {
                double aij = a[i * 12 + j];
                double tau, t, c, s;
                if (fabs(aij) <= 1e-16 * scale) {
                    continue;
                }
                tau = (a[j * 12 + j] - a[i * 12 + i]) / (2.0 * aij);
                t = (tau >= 0.0 ? 1.0 : -1.0) /
                    (fabs(tau) + sqrt(1.0 + tau * tau));
                c = 1.0 / sqrt(1.0 + t * t);
                s = t * c;
                {
                    int k;
                    double aii = a[i * 12 + i];
                    double ajj = a[j * 12 + j];
                    a[i * 12 + i] = aii - t * aij;
                    a[j * 12 + j] = ajj + t * aij;
                    a[i * 12 + j] = 0.0;
                    a[j * 12 + i] = 0.0;
                    for (k = 0; k < 12; k++) {
                        double aik, ajk;
                        if (k == i || k == j) {
                            continue;
                        }
                        aik = a[i * 12 + k];
                        ajk = a[j * 12 + k];
                        a[i * 12 + k] = c * aik - s * ajk;
                        a[k * 12 + i] = a[i * 12 + k];
                        a[j * 12 + k] = s * aik + c * ajk;
                        a[k * 12 + j] = a[j * 12 + k];
                    }
                    for (k = 0; k < 12; k++) {
                        double vik = vectors[k * 12 + i];
                        double vjk = vectors[k * 12 + j];
                        vectors[k * 12 + i] = c * vik - s * vjk;
                        vectors[k * 12 + j] = s * vik + c * vjk;
                    }
                }
            }
        }
    }
    for (i = 0; i < 12; i++) {
        values[i] = a[i * 12 + i];
    }
}

static void
stabilize_cov12(double *cov)
{
    int i, j;
    for (i = 0; i < 12; i++) {
        for (j = i + 1; j < 12; j++) {
            double s = 0.5 * (cov[i * 12 + j] + cov[j * 12 + i]);
            cov[i * 12 + j] = s;
            cov[j * 12 + i] = s;
        }
    }
    for (i = 0; i < 144; i++) {
        if (!isfinite(cov[i])) {
            /* Match numpy.linalg.eigh failing on non-finite input: return the
             * symmetrised matrix untouched. */
            return;
        }
    }
    if (cholesky_ok12(cov)) {
        return;
    }
    {
        double values[12];
        double vectors[144];
        double result[144];
        int floored = 0;
        jacobi_eigen12(cov, values, vectors);
        for (i = 0; i < 12; i++) {
            if (values[i] < 1e-12) {
                values[i] = 1e-12;
                floored = 1;
            }
        }
        if (!floored) {
            /* Match numpy.linalg.eigh: leave the symmetrised matrix alone
             * when its eigenvalues are already above the floor. */
            return;
        }
        for (i = 0; i < 12; i++) {
            for (j = 0; j < 12; j++) {
                double sum = 0.0;
                int k;
                for (k = 0; k < 12; k++) {
                    sum += vectors[i * 12 + k] * values[k] *
                           vectors[j * 12 + k];
                }
                result[i * 12 + j] = sum;
            }
        }
        for (i = 0; i < 12; i++) {
            for (j = i + 1; j < 12; j++) {
                double s = 0.5 * (result[i * 12 + j] +
                                  result[j * 12 + i]);
                result[i * 12 + j] = s;
                result[j * 12 + i] = s;
            }
        }
        memcpy(cov, result, sizeof(result));
    }
}

/* ------------------------------------------------------------------ */
/* EKF propagation / update                                            */
/* ------------------------------------------------------------------ */

static void
ekf_propagate_core(
    const double *pos, const double *vel, const double *rot,
    const double *angvel, const double *lin_acc, const double *cov,
    double dt, double acceleration_gain, double lin_noise,
    double ang_noise, int adaptive, double static_scale,
    double stationary_speed, double moving_speed, int stabilize,
    double *out_pos, double *out_vel, double *out_rot, double *out_cov)
{
    double p[3], v[3], r[4], acc[3];
    int i, j;
    double speed, scale, sa, sal, q_pos, q_vel, q_rot, q_omega;
    double temp[144];
    double result[144];

    for (i = 0; i < 3; i++) {
        acc[i] = lin_acc[i] * acceleration_gain;
        p[i] = pos[i] + vel[i] * dt + 0.5 * acc[i] * dt * dt;
        v[i] = vel[i] + acc[i] * dt;
    }

    if (fabs(angvel[0]) + fabs(angvel[1]) + fabs(angvel[2]) > 1e-12) {
        double rv[3];
        double qd[4], q[4];
        rv[0] = angvel[0] * dt;
        rv[1] = angvel[1] * dt;
        rv[2] = angvel[2] * dt;
        quat_from_rotvec(rv, qd);
        quat_multiply(qd, rot, q);
        normalize_quat_inplace(q, r);
    } else {
        normalize_quat_inplace(rot, r);
    }

    speed = hypot3(v[0], v[1], v[2]);
    if (!adaptive || static_scale >= 1.0) {
        scale = 1.0;
    } else {
        double span = fmax(1e-6, moving_speed - stationary_speed);
        double amount = clamp_double((speed - stationary_speed) / span, 0.0, 1.0);
        amount = amount * amount * (3.0 - 2.0 * amount);
        scale = static_scale + (1.0 - static_scale) * amount;
    }
    sa = lin_noise * scale;
    sal = ang_noise * scale;
    q_pos = (sa * dt * dt * 0.5) * (sa * dt * dt * 0.5);
    q_vel = (sa * dt) * (sa * dt);
    q_rot = (sal * dt * dt * 0.5) * (sal * dt * dt * 0.5);
    q_omega = (sal * dt) * (sal * dt);

    /* temp = F * P; F is identity with dt at (0:3,3:6) and (6:9,9:12). */
    for (i = 0; i < 12; i++) {
        int row_src = -1;
        if ((i >= 0 && i <= 2) || (i >= 6 && i <= 8)) {
            row_src = i + 3;
        }
        if (row_src >= 0) {
            for (j = 0; j < 12; j++) {
                temp[i * 12 + j] =
                    cov[i * 12 + j] + dt * cov[row_src * 12 + j];
            }
        } else {
            for (j = 0; j < 12; j++) {
                temp[i * 12 + j] = cov[i * 12 + j];
            }
        }
    }
    /* result = temp * F^T. */
    for (i = 0; i < 12; i++) {
        for (j = 0; j < 12; j++) {
            if ((j >= 0 && j <= 2) || (j >= 6 && j <= 8)) {
                result[i * 12 + j] =
                    temp[i * 12 + j] + dt * temp[i * 12 + j + 3];
            } else {
                result[i * 12 + j] = temp[i * 12 + j];
            }
        }
    }
    for (i = 0; i < 3; i++) {
        result[(i + 0) * 12 + i + 0] += q_pos;
        result[(i + 3) * 12 + i + 3] += q_vel;
        result[(i + 6) * 12 + i + 6] += q_rot;
        result[(i + 9) * 12 + i + 9] += q_omega;
    }
    if (stabilize) {
        stabilize_cov12(result);
    }
    for (i = 0; i < 3; i++) {
        out_pos[i] = p[i];
        out_vel[i] = v[i];
    }
    for (i = 0; i < 4; i++) {
        out_rot[i] = r[i];
    }
    memcpy(out_cov, result, sizeof(result));
}

/* Solve A * X = B for n x n A and n x m B.  Returns 0 on singular matrix. */
static int
solve_linear(int n, int m, const double *A_in, const double *B_in,
             double *X_out)
{
    double A[36];
    double B[78];
    int i, j, k;
    memcpy(A, A_in, (size_t)n * n * sizeof(double));
    memcpy(B, B_in, (size_t)n * m * sizeof(double));
    for (i = 0; i < n; i++) {
        int pivot = i;
        double best = fabs(A[i * n + i]);
        for (j = i + 1; j < n; j++) {
            double value = fabs(A[j * n + i]);
            if (value > best) {
                best = value;
                pivot = j;
            }
        }
        if (!(best > 0.0) || !isfinite(best)) {
            return 0;
        }
        if (pivot != i) {
            for (k = 0; k < n; k++) {
                double tmp = A[i * n + k];
                A[i * n + k] = A[pivot * n + k];
                A[pivot * n + k] = tmp;
            }
            for (k = 0; k < m; k++) {
                double tmp = B[i * m + k];
                B[i * m + k] = B[pivot * m + k];
                B[pivot * m + k] = tmp;
            }
        }
        {
            double diag = A[i * n + i];
            for (j = i + 1; j < n; j++) {
                double factor = A[j * n + i] / diag;
                if (factor == 0.0) {
                    continue;
                }
                A[j * n + i] = 0.0;
                for (k = i + 1; k < n; k++) {
                    A[j * n + k] -= factor * A[i * n + k];
                }
                for (k = 0; k < m; k++) {
                    B[j * m + k] -= factor * B[i * m + k];
                }
            }
        }
    }
    for (i = n - 1; i >= 0; i--) {
        double diag = A[i * n + i];
        if (!(fabs(diag) > 0.0) || !isfinite(diag)) {
            return 0;
        }
        for (k = 0; k < m; k++) {
            double sum = B[i * m + k];
            for (j = i + 1; j < n; j++) {
                sum -= A[i * n + j] * X_out[j * m + k];
            }
            X_out[i * m + k] = sum / diag;
        }
    }
    return 1;
}

static PyObject *
py_ekf_propagate(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *pos, *vel, *rot, *angvel, *lin_acc, *cov;
    double *out_pos, *out_vel, *out_rot, *out_cov;
    double dt, gain, lin_noise, ang_noise, static_scale;
    double stationary_speed, moving_speed;
    int adaptive, stabilize;
    (void)self;

    if (nargs != 19) {
        PyErr_SetString(PyExc_TypeError, "ekf_propagate expects 19 arguments");
        return NULL;
    }
    pos = take_buf(bufs, &nb, args[0], 3, 0);
    vel = take_buf(bufs, &nb, args[1], 3, 0);
    rot = take_buf(bufs, &nb, args[2], 4, 0);
    angvel = take_buf(bufs, &nb, args[3], 3, 0);
    lin_acc = take_buf(bufs, &nb, args[4], 3, 0);
    cov = take_buf(bufs, &nb, args[5], 144, 0);
    if (!pos || !vel || !rot || !angvel || !lin_acc || !cov) {
        return unsupported(bufs, nb);
    }
    dt = PyFloat_AsDouble(args[6]);
    gain = PyFloat_AsDouble(args[7]);
    lin_noise = PyFloat_AsDouble(args[8]);
    ang_noise = PyFloat_AsDouble(args[9]);
    adaptive = PyObject_IsTrue(args[10]);
    static_scale = PyFloat_AsDouble(args[11]);
    stationary_speed = PyFloat_AsDouble(args[12]);
    moving_speed = PyFloat_AsDouble(args[13]);
    stabilize = PyObject_IsTrue(args[14]);
    if (PyErr_Occurred()) {
        return unsupported(bufs, nb);
    }
    out_pos = take_buf(bufs, &nb, args[15], 3, 1);
    out_vel = take_buf(bufs, &nb, args[16], 3, 1);
    out_rot = take_buf(bufs, &nb, args[17], 4, 1);
    out_cov = take_buf(bufs, &nb, args[18], 144, 1);
    if (!out_pos || !out_vel || !out_rot || !out_cov) {
        return unsupported(bufs, nb);
    }
    if (dt > 0.0) {
        ekf_propagate_core(
            pos, vel, rot, angvel, lin_acc, cov, dt, gain, lin_noise,
            ang_noise, adaptive, static_scale, stationary_speed,
            moving_speed, stabilize, out_pos, out_vel, out_rot, out_cov);
    } else {
        memcpy(out_pos, pos, 3 * sizeof(double));
        memcpy(out_vel, vel, 3 * sizeof(double));
        memcpy(out_rot, rot, 4 * sizeof(double));
        memcpy(out_cov, cov, 144 * sizeof(double));
        if (stabilize) {
            stabilize_cov12(out_cov);
        }
    }
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

typedef struct {
    int accepted;
    int gate_rejected;
    double nis;
    double position_norm;
    double angle_norm;
} EkfUpdateResult;

static void
ekf_update_core(
    double *pos, double *vel, double *rot, double *angvel,
    double *lin_acc, double *ang_acc, double *cov,
    const double *meas_pos, const double *meas_rot,
    const double *pos_cov_in, const double *ori_cov_in,
    double dt, double gain, double lin_noise, double ang_noise,
    int adaptive, double static_scale, double stationary_speed,
    double moving_speed, double tau, double accel_clamp,
    double ang_clamp, double confidence, EkfUpdateResult *result)
{
    double p[3], v[3], r[4], w[3], la[3], aa[3];
    double P[144], prop_cov[144];
    double residual[6], rp[3], rr[3];
    double Rpos[9], Rori[9];
    double hp[72];
    double innovation[36];
    double rhs[78];
    double solved[78];
    double gain_mat[72];
    double correction[12];
    double new_cov[144];
    double nis;
    int gate_rejected = 0;
    int i, j, k;

    result->accepted = 0;
    result->gate_rejected = 0;
    result->nis = 0.0;
    result->position_norm = 0.0;
    result->angle_norm = 0.0;

    memcpy(p, pos, 3 * sizeof(double));
    memcpy(v, vel, 3 * sizeof(double));
    memcpy(r, rot, 4 * sizeof(double));
    memcpy(w, angvel, 3 * sizeof(double));
    memcpy(la, lin_acc, 3 * sizeof(double));
    memcpy(aa, ang_acc, 3 * sizeof(double));
    memcpy(P, cov, sizeof(P));

    if (dt > 0.0) {
        ekf_propagate_core(
            p, v, r, w, la, P, dt, gain, lin_noise, ang_noise, adaptive,
            static_scale, stationary_speed, moving_speed, 0, p, v, r,
            prop_cov);
        memcpy(P, prop_cov, sizeof(P));
    }

    for (i = 0; i < 3; i++) {
        rp[i] = meas_pos[i] - p[i];
        residual[i] = rp[i];
    }
    {
        double mrot[4], prev_inv[4], diff[4];
        normalize_quat_inplace(meas_rot, mrot);
        prev_inv[0] = -r[0];
        prev_inv[1] = -r[1];
        prev_inv[2] = -r[2];
        prev_inv[3] = r[3];
        quat_multiply(mrot, prev_inv, diff);
        quat_to_rotvec(diff, rr);
        residual[3] = rr[0];
        residual[4] = rr[1];
        residual[5] = rr[2];
    }

    {
        double scale = 1.0 / fmax(0.05, fmin(1.0, confidence));
        for (i = 0; i < 9; i++) {
            Rpos[i] = pos_cov_in[i] * scale;
            Rori[i] = ori_cov_in[i] * scale;
        }
    }

    /* hp = H P, H selects rows 0:3 and 6:9. */
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 12; j++) {
            hp[i * 12 + j] = P[i * 12 + j];
            hp[(i + 3) * 12 + j] = P[(i + 6) * 12 + j];
        }
    }
    memset(innovation, 0, sizeof(innovation));
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            innovation[i * 6 + j] = P[i * 12 + j] + Rpos[i * 3 + j];
            innovation[i * 6 + (j + 3)] = P[i * 12 + (j + 6)];
            innovation[(i + 3) * 6 + j] = P[(i + 6) * 12 + j];
            innovation[(i + 3) * 6 + (j + 3)] =
                P[(i + 6) * 12 + (j + 6)] + Rori[i * 3 + j];
        }
    }
    for (i = 0; i < 6; i++) {
        rhs[i * 13] = residual[i];
        for (j = 0; j < 12; j++) {
            rhs[i * 13 + 1 + j] = hp[i * 12 + j];
        }
    }
    if (solve_linear(6, 13, innovation, rhs, solved)) {
        nis = 0.0;
        for (i = 0; i < 6; i++) {
            nis += residual[i] * solved[i * 13];
        }
    } else {
        nis = INFINITY;
    }

    if (!isfinite(nis)) {
        stabilize_cov12(P);
        memcpy(cov, P, sizeof(P));
        memcpy(pos, p, 3 * sizeof(double));
        memcpy(vel, v, 3 * sizeof(double));
        memcpy(rot, r, 4 * sizeof(double));
        memcpy(angvel, w, 3 * sizeof(double));
        result->nis = nis;
        result->gate_rejected = 1;
        return;
    }
    if (nis > 25.0) {
        double inflation;
        gate_rejected = 1;
        inflation = fmin(64.0, nis / 25.0);
        for (i = 0; i < 3; i++) {
            for (j = 0; j < 3; j++) {
                innovation[i * 6 + j] +=
                    Rpos[i * 3 + j] * (inflation - 1.0);
                innovation[(i + 3) * 6 + (j + 3)] +=
                    Rori[i * 3 + j] * (inflation - 1.0);
            }
        }
        if (!solve_linear(6, 13, innovation, rhs, solved)) {
            stabilize_cov12(P);
            memcpy(cov, P, sizeof(P));
            memcpy(pos, p, 3 * sizeof(double));
            memcpy(vel, v, 3 * sizeof(double));
            memcpy(rot, r, 4 * sizeof(double));
            memcpy(angvel, w, 3 * sizeof(double));
            result->nis = nis;
            result->gate_rejected = 1;
            return;
        }
        nis = 0.0;
        for (i = 0; i < 6; i++) {
            nis += residual[i] * solved[i * 13];
        }
        if (nis > 50.0) {
            stabilize_cov12(P);
            memcpy(cov, P, sizeof(P));
            memcpy(pos, p, 3 * sizeof(double));
            memcpy(vel, v, 3 * sizeof(double));
            memcpy(rot, r, 4 * sizeof(double));
            memcpy(angvel, w, 3 * sizeof(double));
            result->nis = nis;
            result->gate_rejected = 1;
            return;
        }
    }

    /* gain = X[:,1:].T (12 x 6); correction = gain * residual. */
    for (i = 0; i < 12; i++) {
        for (j = 0; j < 6; j++) {
            gain_mat[i * 6 + j] = solved[j * 13 + 1 + i];
        }
    }
    for (i = 0; i < 12; i++) {
        double sum = 0.0;
        for (j = 0; j < 6; j++) {
            sum += gain_mat[i * 6 + j] * residual[j];
        }
        correction[i] = sum;
    }
    for (i = 0; i < 12; i++) {
        if (!isfinite(correction[i])) {
            stabilize_cov12(P);
            memcpy(cov, P, sizeof(P));
            memcpy(pos, p, 3 * sizeof(double));
            memcpy(vel, v, 3 * sizeof(double));
            memcpy(rot, r, 4 * sizeof(double));
            memcpy(angvel, w, 3 * sizeof(double));
            result->nis = nis;
            result->gate_rejected = gate_rejected;
            return;
        }
    }

    for (i = 0; i < 3; i++) {
        p[i] += correction[i];
        v[i] += correction[3 + i];
    }
    {
        double rv[3], dq[4], q[4];
        rv[0] = correction[6];
        rv[1] = correction[7];
        rv[2] = correction[8];
        quat_from_rotvec(rv, dq);
        quat_multiply(dq, r, q);
        normalize_quat_inplace(q, r);
    }
    for (i = 0; i < 3; i++) {
        w[i] += correction[9 + i];
    }

    /* P_new = P - gain * hp */
    for (i = 0; i < 12; i++) {
        for (j = 0; j < 12; j++) {
            double sum = 0.0;
            for (k = 0; k < 6; k++) {
                sum += gain_mat[i * 6 + k] * hp[k * 12 + j];
            }
            new_cov[i * 12 + j] = P[i * 12 + j] - sum;
        }
    }
    stabilize_cov12(new_cov);
    memcpy(P, new_cov, sizeof(P));

    if (dt > 1e-3) {
        double blend = 1.0 - exp(-dt / tau);
        double la_speed, aa_speed;
        for (i = 0; i < 3; i++) {
            double measured = correction[3 + i] / dt;
            la[i] += blend * (measured - la[i]);
        }
        for (i = 0; i < 3; i++) {
            double measured = correction[9 + i] / dt;
            aa[i] += blend * (measured - aa[i]);
        }
        la_speed = hypot3(la[0], la[1], la[2]);
        if (la_speed > accel_clamp) {
            double f = accel_clamp / la_speed;
            for (i = 0; i < 3; i++) {
                la[i] *= f;
            }
        }
        aa_speed = hypot3(aa[0], aa[1], aa[2]);
        if (aa_speed > ang_clamp) {
            double f = ang_clamp / aa_speed;
            for (i = 0; i < 3; i++) {
                aa[i] *= f;
            }
        }
    }

    memcpy(pos, p, 3 * sizeof(double));
    memcpy(vel, v, 3 * sizeof(double));
    memcpy(rot, r, 4 * sizeof(double));
    memcpy(angvel, w, 3 * sizeof(double));
    memcpy(lin_acc, la, 3 * sizeof(double));
    memcpy(ang_acc, aa, 3 * sizeof(double));
    memcpy(cov, P, sizeof(P));
    result->accepted = 1;
    result->gate_rejected = gate_rejected;
    result->nis = nis;
    result->position_norm = hypot3(rp[0], rp[1], rp[2]);
    result->angle_norm = hypot3(rr[0], rr[1], rr[2]);
}

static PyObject *
py_ekf_update(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *pos, *vel, *rot, *angvel, *lin_acc, *ang_acc, *cov;
    double *meas_pos, *meas_rot, *pos_cov_in, *ori_cov_in;
    double dt, gain, lin_noise, ang_noise, static_scale;
    double stationary_speed, moving_speed, tau, accel_clamp, ang_clamp;
    double confidence;
    int adaptive;
    EkfUpdateResult result;
    (void)self;

    if (nargs != 23) {
        PyErr_SetString(PyExc_TypeError, "ekf_update expects 23 arguments");
        return NULL;
    }
    pos = take_buf(bufs, &nb, args[0], 3, 1);
    vel = take_buf(bufs, &nb, args[1], 3, 1);
    rot = take_buf(bufs, &nb, args[2], 4, 1);
    angvel = take_buf(bufs, &nb, args[3], 3, 1);
    lin_acc = take_buf(bufs, &nb, args[4], 3, 1);
    ang_acc = take_buf(bufs, &nb, args[5], 3, 1);
    cov = take_buf(bufs, &nb, args[6], 144, 1);
    if (!pos || !vel || !rot || !angvel || !lin_acc || !ang_acc || !cov) {
        return unsupported(bufs, nb);
    }
    dt = PyFloat_AsDouble(args[7]);
    gain = PyFloat_AsDouble(args[8]);
    lin_noise = PyFloat_AsDouble(args[9]);
    ang_noise = PyFloat_AsDouble(args[10]);
    adaptive = PyObject_IsTrue(args[11]);
    static_scale = PyFloat_AsDouble(args[12]);
    stationary_speed = PyFloat_AsDouble(args[13]);
    moving_speed = PyFloat_AsDouble(args[14]);
    tau = PyFloat_AsDouble(args[15]);
    accel_clamp = PyFloat_AsDouble(args[16]);
    ang_clamp = PyFloat_AsDouble(args[17]);
    if (PyErr_Occurred()) {
        return unsupported(bufs, nb);
    }
    meas_pos = take_buf(bufs, &nb, args[18], 3, 0);
    meas_rot = take_buf(bufs, &nb, args[19], 4, 0);
    pos_cov_in = take_buf(bufs, &nb, args[20], 9, 0);
    ori_cov_in = take_buf(bufs, &nb, args[21], 9, 0);
    confidence = PyFloat_AsDouble(args[22]);
    if (PyErr_Occurred()) {
        return unsupported(bufs, nb);
    }
    if (!meas_pos || !meas_rot || !pos_cov_in || !ori_cov_in) {
        return unsupported(bufs, nb);
    }

    ekf_update_core(
        pos, vel, rot, angvel, lin_acc, ang_acc, cov,
        meas_pos, meas_rot, pos_cov_in, ori_cov_in,
        dt, gain, lin_noise, ang_noise, adaptive, static_scale,
        stationary_speed, moving_speed, tau, accel_clamp, ang_clamp,
        confidence, &result);
    release_all(bufs, nb);
    return Py_BuildValue(
        "(idddi)", result.accepted, result.nis, result.position_norm,
        result.angle_norm, result.gate_rejected);
}

/* Persistent EKF engine: keeps borrowed pointers to the Python-owned state
 * arrays so per-frame updates only marshal the measurement (four buffers and
 * two scalars) instead of all 23 arguments.  Python still owns the arrays and
 * falls back to the stateless entry point if anything does not support the
 * buffer protocol. */
#define FASTCALL_METHOD(name) ((PyCFunction)(void (*)(void))(name))

typedef struct {
    PyObject_HEAD
    Buf bufs[7];
    int bound;
    double *pos, *vel, *rot, *angvel, *lin_acc, *ang_acc, *cov;
    double lin_noise, ang_noise, static_scale;
    double stationary_speed, moving_speed, tau, accel_clamp, ang_clamp;
    int adaptive;
} EkfEngine;

static void
ekf_engine_release(EkfEngine *self)
{
    release_all(self->bufs, 7);
    self->bound = 0;
    self->pos = self->vel = self->rot = self->angvel = NULL;
    self->lin_acc = self->ang_acc = self->cov = NULL;
}

static void
ekf_engine_dealloc(EkfEngine *self)
{
    ekf_engine_release(self);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *
ekf_engine_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    EkfEngine *self = (EkfEngine *)type->tp_alloc(type, 0);
    (void)args;
    (void)kwds;
    if (self == NULL) {
        return NULL;
    }
    memset(self->bufs, 0, sizeof(self->bufs));
    self->lin_noise = 1.0;
    self->ang_noise = 2.0;
    self->static_scale = 0.2;
    self->stationary_speed = 0.02;
    self->moving_speed = 0.10;
    self->tau = 0.12;
    self->accel_clamp = 30.0;
    self->ang_clamp = 200.0;
    self->adaptive = 1;
    return (PyObject *)self;
}

static PyObject *
ekf_engine_bind(EkfEngine *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf fresh[7];
    static const size_t sizes[7] = {3, 3, 4, 3, 3, 3, 144};
    int i;

    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "EkfEngine.bind expects 7 arguments");
        return NULL;
    }
    memset(fresh, 0, sizeof(fresh));
    for (i = 0; i < 7; i++) {
        if (!buf_get(&fresh[i], args[i], 1) ||
            (size_t)fresh[i].view.len < sizes[i] * sizeof(double)) {
            release_all(fresh, i + 1);
            PyErr_Clear();
            Py_RETURN_NOTIMPLEMENTED;
        }
    }
    release_all(self->bufs, 7);
    for (i = 0; i < 7; i++) {
        self->bufs[i] = fresh[i];
    }
    self->pos = (double *)self->bufs[0].view.buf;
    self->vel = (double *)self->bufs[1].view.buf;
    self->rot = (double *)self->bufs[2].view.buf;
    self->angvel = (double *)self->bufs[3].view.buf;
    self->lin_acc = (double *)self->bufs[4].view.buf;
    self->ang_acc = (double *)self->bufs[5].view.buf;
    self->cov = (double *)self->bufs[6].view.buf;
    self->bound = 1;
    Py_RETURN_TRUE;
}

static PyObject *
ekf_engine_configure(EkfEngine *self, PyObject *const *args, Py_ssize_t nargs)
{
    double lin_noise, ang_noise, static_scale;
    double stationary_speed, moving_speed, tau, accel_clamp, ang_clamp;
    int adaptive;
    if (nargs != 9) {
        PyErr_SetString(
            PyExc_TypeError, "EkfEngine.configure expects 9 arguments");
        return NULL;
    }
    /* Parse everything before mutating so a bad argument cannot leave the
     * engine with a half-updated configuration. */
    lin_noise = PyFloat_AsDouble(args[0]);
    ang_noise = PyFloat_AsDouble(args[1]);
    adaptive = PyObject_IsTrue(args[2]);
    static_scale = PyFloat_AsDouble(args[3]);
    stationary_speed = PyFloat_AsDouble(args[4]);
    moving_speed = PyFloat_AsDouble(args[5]);
    tau = PyFloat_AsDouble(args[6]);
    accel_clamp = PyFloat_AsDouble(args[7]);
    ang_clamp = PyFloat_AsDouble(args[8]);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NOTIMPLEMENTED;
    }
    self->lin_noise = lin_noise;
    self->ang_noise = ang_noise;
    self->adaptive = adaptive;
    self->static_scale = static_scale;
    self->stationary_speed = stationary_speed;
    self->moving_speed = moving_speed;
    self->tau = tau;
    self->accel_clamp = accel_clamp;
    self->ang_clamp = ang_clamp;
    Py_RETURN_TRUE;
}

static PyObject *
ekf_engine_update(EkfEngine *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double dt, confidence, gain;
    double *meas_pos, *meas_rot, *pos_cov_in, *ori_cov_in;
    EkfUpdateResult result;

    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "EkfEngine.update expects 6 arguments");
        return NULL;
    }
    if (!self->bound) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    dt = PyFloat_AsDouble(args[0]);
    confidence = PyFloat_AsDouble(args[1]);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NOTIMPLEMENTED;
    }
    meas_pos = take_buf(bufs, &nb, args[2], 3, 0);
    meas_rot = take_buf(bufs, &nb, args[3], 4, 0);
    pos_cov_in = take_buf(bufs, &nb, args[4], 9, 0);
    ori_cov_in = take_buf(bufs, &nb, args[5], 9, 0);
    if (!meas_pos || !meas_rot || !pos_cov_in || !ori_cov_in) {
        return unsupported(bufs, nb);
    }
    gain = 0.5 * exp(-fmax(0.0, dt) / 0.10);
    ekf_update_core(
        self->pos, self->vel, self->rot, self->angvel,
        self->lin_acc, self->ang_acc, self->cov,
        meas_pos, meas_rot, pos_cov_in, ori_cov_in,
        dt, gain, self->lin_noise, self->ang_noise, self->adaptive,
        self->static_scale, self->stationary_speed, self->moving_speed,
        self->tau, self->accel_clamp, self->ang_clamp, confidence, &result);
    release_all(bufs, nb);
    return Py_BuildValue(
        "(idddi)", result.accepted, result.nis, result.position_norm,
        result.angle_norm, result.gate_rejected);
}

static PyObject *
ekf_engine_predict(EkfEngine *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double dt, gain;
    double *out_pos, *out_vel, *out_rot, *out_cov;

    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "EkfEngine.predict expects 5 arguments");
        return NULL;
    }
    if (!self->bound) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    dt = PyFloat_AsDouble(args[0]);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        Py_RETURN_NOTIMPLEMENTED;
    }
    out_pos = take_buf(bufs, &nb, args[1], 3, 1);
    out_vel = take_buf(bufs, &nb, args[2], 3, 1);
    out_rot = take_buf(bufs, &nb, args[3], 4, 1);
    out_cov = take_buf(bufs, &nb, args[4], 144, 1);
    if (!out_pos || !out_vel || !out_rot || !out_cov) {
        return unsupported(bufs, nb);
    }
    if (dt > 0.0) {
        gain = 0.5 * exp(-dt / 0.10);
        ekf_propagate_core(
            self->pos, self->vel, self->rot, self->angvel, self->lin_acc,
            self->cov, dt, gain, self->lin_noise, self->ang_noise,
            self->adaptive, self->static_scale, self->stationary_speed,
            self->moving_speed, 0, out_pos, out_vel, out_rot, out_cov);
    } else {
        memcpy(out_pos, self->pos, 3 * sizeof(double));
        memcpy(out_vel, self->vel, 3 * sizeof(double));
        memcpy(out_rot, self->rot, 4 * sizeof(double));
        memcpy(out_cov, self->cov, 144 * sizeof(double));
    }
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

static PyMethodDef ekf_engine_methods[] = {
    {"bind", FASTCALL_METHOD(ekf_engine_bind), METH_FASTCALL,
     "Bind persistent state arrays for in-place updates."},
    {"configure", FASTCALL_METHOD(ekf_engine_configure), METH_FASTCALL,
     "Update filter noise and acceleration parameters."},
    {"update", FASTCALL_METHOD(ekf_engine_update), METH_FASTCALL,
     "Apply one measurement update to the bound state."},
    {"predict", FASTCALL_METHOD(ekf_engine_predict), METH_FASTCALL,
     "Propagate the bound state into fresh output arrays."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject EkfEngineType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "openvrcardboard._native.EkfEngine",
    .tp_basicsize = sizeof(EkfEngine),
    .tp_dealloc = (destructor)ekf_engine_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Persistent in-place error-state Kalman filter engine.",
    .tp_methods = ekf_engine_methods,
    .tp_new = ekf_engine_new,
};

static PyObject *
py_ekf_sigmas(PyObject *self, PyObject *arg)
{
    Buf buf;
    double *cov;
    (void)self;
    if (!buf_get(&buf, arg, 0)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    if ((size_t)buf.view.len < 144 * sizeof(double)) {
        PyBuffer_Release(&buf.view);
        Py_RETURN_NOTIMPLEMENTED;
    }
    cov = (double *)buf.view.buf;
    if (!sigma3_finite(cov, 12, 0) || !sigma3_finite(cov, 12, 6)) {
        PyBuffer_Release(&buf.view);
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        double pos = safe_sigma_stride(cov, 12, 0);
        double ori = safe_sigma_stride(cov, 12, 6);
        PyBuffer_Release(&buf.view);
        return Py_BuildValue("(dd)", pos, ori);
    }
}

static PyObject *
py_safe_sigma3(PyObject *self, PyObject *arg)
{
    Buf buf;
    double *cov;
    (void)self;
    if (!buf_get(&buf, arg, 0)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    if ((size_t)buf.view.len < 9 * sizeof(double)) {
        PyBuffer_Release(&buf.view);
        Py_RETURN_NOTIMPLEMENTED;
    }
    cov = (double *)buf.view.buf;
    if (!sigma3_finite(cov, 3, 0)) {
        PyBuffer_Release(&buf.view);
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        double value = safe_sigma_stride(cov, 3, 0);
        PyBuffer_Release(&buf.view);
        return PyFloat_FromDouble(value);
    }
}

/* ------------------------------------------------------------------ */
/* Projection                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    double R[9];
    double fx, fy, cx, cy;
    double k1, k2, p1, p2, k3, k4, k5, k6;
    int rational;
} ProjectionCamera;

static int
projection_setup(const double *rvec, const double *matrix,
                 const double *dist, Py_ssize_t dist_len,
                 ProjectionCamera *cam)
{
    rotation_matrix_from_rotvec(rvec, cam->R);
    cam->fx = matrix[0];
    cam->fy = matrix[4];
    cam->cx = matrix[2];
    cam->cy = matrix[5];
    cam->k1 = cam->k2 = cam->p1 = cam->p2 = cam->k3 = 0.0;
    cam->k4 = cam->k5 = cam->k6 = 0.0;
    cam->rational = 0;
    if (dist_len == 0) {
        return 1;
    }
    if (dist_len != 4 && dist_len != 5 && dist_len != 8) {
        return 0;
    }
    cam->k1 = dist[0];
    cam->k2 = dist[1];
    cam->p1 = dist[2];
    cam->p2 = dist[3];
    if (dist_len >= 5) {
        cam->k3 = dist[4];
    }
    if (dist_len == 8) {
        cam->k4 = dist[5];
        cam->k5 = dist[6];
        cam->k6 = dist[7];
        cam->rational = 1;
    }
    return 1;
}

static inline void
project_one(const ProjectionCamera *cam, const double *K,
            const double *tvec, const double *obj, double *out_u,
            double *out_v)
{
    double x = cam->R[0] * obj[0] + cam->R[1] * obj[1] + cam->R[2] * obj[2] +
               tvec[0];
    double y = cam->R[3] * obj[0] + cam->R[4] * obj[1] + cam->R[5] * obj[2] +
               tvec[1];
    double z = cam->R[6] * obj[0] + cam->R[7] * obj[1] + cam->R[8] * obj[2] +
               tvec[2];
    double inv_z = 1.0 / z;
    double xn = x * inv_z;
    double yn = y * inv_z;
    double r2 = xn * xn + yn * yn;
    double radial;
    double xd, yd;
    if (z == 0.0 || !isfinite(inv_z)) {
        *out_u = NAN;
        *out_v = NAN;
        return;
    }
    radial = 1.0 + cam->k1 * r2 + cam->k2 * r2 * r2 +
             cam->k3 * r2 * r2 * r2;
    if (cam->rational) {
        radial /= 1.0 + cam->k4 * r2 + cam->k5 * r2 * r2 +
                  cam->k6 * r2 * r2 * r2;
    }
    xd = xn * radial + 2.0 * cam->p1 * xn * yn +
         cam->p2 * (r2 + 2.0 * xn * xn);
    yd = yn * radial + cam->p1 * (r2 + 2.0 * yn * yn) +
         2.0 * cam->p2 * xn * yn;
    /* Match cv2.projectPoints: it uses only fx, fy, cx and cy from the
     * camera matrix and ignores skew and the bottom row. */
    (void)K;
    *out_u = cam->fx * xd + cam->cx;
    *out_v = cam->fy * yd + cam->cy;
}

static PyObject *
py_project_points(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *objects, *rvec, *tvec, *matrix, *dist = NULL;
    Py_ssize_t dist_len = 0;
    Py_ssize_t npoints;
    double *out;
    ProjectionCamera cam;
    Py_ssize_t i;
    (void)self;

    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "project_points expects 6 arguments");
        return NULL;
    }
    if (!PyObject_CheckBuffer(args[0])) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        /* Object points length is deduced from the output array. */
        Buf probe;
        if (!buf_get(&probe, args[5], 1)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        npoints = probe.view.len / (2 * (Py_ssize_t)sizeof(double));
        PyBuffer_Release(&probe.view);
    }
    objects = take_buf(bufs, &nb, args[0], (size_t)npoints * 3, 0);
    rvec = take_buf(bufs, &nb, args[1], 3, 0);
    tvec = take_buf(bufs, &nb, args[2], 3, 0);
    matrix = take_buf(bufs, &nb, args[3], 9, 0);
    if (!objects || !rvec || !tvec || !matrix) {
        return unsupported(bufs, nb);
    }
    if (nargs >= 5 && args[4] != Py_None) {
        if (!PyObject_CheckBuffer(args[4])) {
            return unsupported(bufs, nb);
        }
        {
            Buf probe;
            if (!buf_get(&probe, args[4], 0)) {
                return unsupported(bufs, nb);
            }
            dist_len = probe.view.len / (Py_ssize_t)sizeof(double);
            PyBuffer_Release(&probe.view);
        }
        if (dist_len > 0) {
            dist = take_buf(bufs, &nb, args[4], (size_t)dist_len, 0);
            if (!dist) {
                return unsupported(bufs, nb);
            }
        }
    }
    out = take_buf(bufs, &nb, args[5], (size_t)npoints * 2, 1);
    if (!out) {
        return unsupported(bufs, nb);
    }
    if (!projection_setup(rvec, matrix, dist, dist_len, &cam)) {
        return unsupported(bufs, nb);
    }
    for (i = 0; i < npoints; i++) {
        project_one(&cam, matrix, tvec, objects + i * 3, &out[i * 2],
                    &out[i * 2 + 1]);
    }
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

static PyObject *
py_rms_difference(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *a, *b;
    Py_ssize_t n;
    double sum = 0.0;
    Py_ssize_t i;
    (void)self;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "rms_difference expects 2 arguments");
        return NULL;
    }
    if (!PyObject_CheckBuffer(args[0]) || !PyObject_CheckBuffer(args[1])) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        Buf probe;
        if (!buf_get(&probe, args[0], 0)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        n = probe.view.len / (Py_ssize_t)sizeof(double);
        PyBuffer_Release(&probe.view);
    }
    a = take_buf(bufs, &nb, args[0], (size_t)n, 0);
    b = take_buf(bufs, &nb, args[1], (size_t)n, 0);
    if (!a || !b) {
        return unsupported(bufs, nb);
    }
    for (i = 0; i < n; i++) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    release_all(bufs, nb);
    return PyFloat_FromDouble(sqrt(sum / (double)(n > 0 ? n : 1)));
}

static PyObject *
py_diagnostics_from_projection(PyObject *self, PyObject *const *args,
                               Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *projected, *observed;
    Py_ssize_t n, count, i, m;
    double total = 0.0;
    PyObject *list;
    (void)self;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError,
                        "diagnostics_from_projection expects 3 arguments");
        return NULL;
    }
    if (!PyObject_CheckBuffer(args[0]) || !PyObject_CheckBuffer(args[1])) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    count = PyLong_AsSsize_t(args[2]);
    if (PyErr_Occurred() || count <= 0) {
        PyErr_Clear();
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        Buf probe;
        if (!buf_get(&probe, args[0], 0)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        n = probe.view.len / (Py_ssize_t)sizeof(double);
        PyBuffer_Release(&probe.view);
    }
    if (n != count * 8) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    projected = take_buf(bufs, &nb, args[0], (size_t)n, 0);
    observed = take_buf(bufs, &nb, args[1], (size_t)n, 0);
    if (!projected || !observed) {
        return unsupported(bufs, nb);
    }
    list = PyList_New(count);
    if (!list) {
        release_all(bufs, nb);
        return NULL;
    }
    for (m = 0; m < count; m++) {
        double sum = 0.0;
        for (i = 0; i < 8; i++) {
            double d = projected[m * 8 + i] - observed[m * 8 + i];
            sum += d * d;
        }
        total += sum;
        {
            PyObject *item = PyFloat_FromDouble(sqrt(sum * 0.125));
            if (!item) {
                Py_DECREF(list);
                release_all(bufs, nb);
                return NULL;
            }
            PyList_SET_ITEM(list, m, item);
        }
    }
    release_all(bufs, nb);
    {
        double error = sqrt(total / (double)(count * 8));
        PyObject *result = Py_BuildValue("(Od)", list, error);
        Py_DECREF(list);
        return result;
    }
}

static PyObject *
py_evaluate_candidates(PyObject *self, PyObject *const *args,
                       Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *objects, *images, *rvecs, *tvecs, *matrix, *dist = NULL;
    double *prev = NULL;
    Py_ssize_t dist_len = 0;
    double *projected_out;
    Py_ssize_t n_candidates, n_points, count, keep_count;
    double max_marker_sq;
    int usable;
    ProjectionCamera cam;
    PyObject *result;
    Py_ssize_t cand, i, j, pi;
    (void)self;

    if (nargs != 12) {
        PyErr_SetString(PyExc_TypeError,
                        "evaluate_candidates expects 12 arguments");
        return NULL;
    }
    if (!PyObject_CheckBuffer(args[0]) || !PyObject_CheckBuffer(args[1]) ||
        !PyObject_CheckBuffer(args[2]) || !PyObject_CheckBuffer(args[3])) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        Buf probe;
        if (!buf_get(&probe, args[2], 0)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        n_candidates = probe.view.len / (3 * (Py_ssize_t)sizeof(double));
        PyBuffer_Release(&probe.view);
        if (n_candidates <= 0) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        if (!buf_get(&probe, args[0], 0)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        n_points = probe.view.len / (3 * (Py_ssize_t)sizeof(double));
        PyBuffer_Release(&probe.view);
    }
    objects = take_buf(bufs, &nb, args[0], (size_t)n_points * 3, 0);
    images = take_buf(bufs, &nb, args[1], (size_t)n_points * 2, 0);
    rvecs = take_buf(bufs, &nb, args[2], (size_t)n_candidates * 3, 0);
    tvecs = take_buf(bufs, &nb, args[3], (size_t)n_candidates * 3, 0);
    matrix = take_buf(bufs, &nb, args[4], 9, 0);
    if (!objects || !images || !rvecs || !tvecs || !matrix) {
        return unsupported(bufs, nb);
    }
    if (args[5] != Py_None) {
        if (!PyObject_CheckBuffer(args[5])) {
            return unsupported(bufs, nb);
        }
        {
            Buf probe;
            if (!buf_get(&probe, args[5], 0)) {
                return unsupported(bufs, nb);
            }
            dist_len = probe.view.len / (Py_ssize_t)sizeof(double);
            PyBuffer_Release(&probe.view);
        }
        if (dist_len > 0) {
            dist = take_buf(bufs, &nb, args[5], (size_t)dist_len, 0);
            if (!dist) {
                return unsupported(bufs, nb);
            }
        }
    }
    count = PyLong_AsSsize_t(args[6]);
    keep_count = PyLong_AsSsize_t(args[7]);
    max_marker_sq = PyFloat_AsDouble(args[8]);
    if (PyErr_Occurred()) {
        return unsupported(bufs, nb);
    }
    usable = PyObject_IsTrue(args[10]);
    if (usable < 0) {
        return unsupported(bufs, nb);
    }
    if (args[9] != Py_None) {
        prev = take_buf(bufs, &nb, args[9], 4, 0);
        if (!prev) {
            return unsupported(bufs, nb);
        }
    } else {
        usable = 0;
    }
    projected_out = take_buf(
        bufs, &nb, args[11], (size_t)n_candidates * (size_t)n_points * 2, 1);
    if (!projected_out) {
        return unsupported(bufs, nb);
    }
    if (count <= 0 || n_points != count * 4) {
        return unsupported(bufs, nb);
    }

    if (count > 64) {
        return unsupported(bufs, nb);
    }
    result = PyList_New(0);
    if (!result) {
        release_all(bufs, nb);
        return NULL;
    }
    for (cand = 0; cand < n_candidates; cand++) {
        const double *rvec = rvecs + cand * 3;
        const double *tvec = tvecs + cand * 3;
        double marker_sq[64];
        double *projected = projected_out + cand * n_points * 2;
        int clean = 1;
        int supported_count = 0;
        int supported_idx[64];
        int all_sorted[64];
        int required;
        double total_sq;
        double error;
        double angle = 0.0;
        PyObject *supported_list;
        PyObject *all_list;
        PyObject *entry;

        if (count > 64) {
            Py_DECREF(result);
            return unsupported(bufs, nb);
        }
        if (!isfinite(rvec[0]) || !isfinite(rvec[1]) || !isfinite(rvec[2]) ||
            !isfinite(tvec[0]) || !isfinite(tvec[1]) || !isfinite(tvec[2]) ||
            tvec[2] <= 1e-4) {
            continue;
        }
        if (!projection_setup(rvec, matrix, dist, dist_len, &cam)) {
            Py_DECREF(result);
            return unsupported(bufs, nb);
        }
        for (pi = 0; pi < n_points; pi++) {
            project_one(&cam, matrix, tvec, objects + pi * 3,
                        &projected[pi * 2], &projected[pi * 2 + 1]);
        }
        total_sq = 0.0;
        for (i = 0; i < count; i++) {
            double sum = 0.0;
            for (j = 0; j < 8; j++) {
                double d = projected[(i * 4) * 2 + j] -
                           images[(i * 4) * 2 + j];
                sum += d * d;
            }
            marker_sq[i] = sum;
        }
        for (i = 0; i < count; i++) {
            if (!isfinite(marker_sq[i]) || marker_sq[i] > max_marker_sq) {
                clean = 0;
                break;
            }
        }
        if (clean) {
            supported_count = (int)count;
            supported_list = PyList_New(count);
            if (!supported_list) {
                Py_DECREF(result);
                release_all(bufs, nb);
                return NULL;
            }
            for (i = 0; i < count; i++) {
                total_sq += marker_sq[i];
                PyList_SET_ITEM(supported_list, i, PyLong_FromSsize_t(i));
            }
            all_list = supported_list;
            Py_INCREF(all_list);
            error = sqrt(total_sq / (8.0 * (double)count));
        } else {
            required = count == 1 ? 1 : (count < 2 ? count : 2);
            for (i = 0; i < count; i++) {
                if (isfinite(marker_sq[i]) && marker_sq[i] <= max_marker_sq) {
                    supported_idx[supported_count++] = (int)i;
                }
            }
            if (supported_count < required) {
                continue;
            }
            /* Stable ascending sort of supported indices by squared error. */
            for (i = 0; i < supported_count; i++) {
                all_sorted[i] = supported_idx[i];
            }
            for (i = 1; i < supported_count; i++) {
                int value = all_sorted[i];
                double key = marker_sq[value];
                j = i - 1;
                while (j >= 0 &&
                       (marker_sq[all_sorted[j]] > key ||
                        (marker_sq[all_sorted[j]] == key &&
                         all_sorted[j] > value))) {
                    all_sorted[j + 1] = all_sorted[j];
                    j--;
                }
                all_sorted[j + 1] = value;
            }
            {
                int used = (int)(keep_count < supported_count
                                     ? keep_count
                                     : supported_count);
                supported_list = PyList_New(used);
                all_list = PyList_New(supported_count);
                if (!supported_list || !all_list) {
                    Py_XDECREF(supported_list);
                    Py_XDECREF(all_list);
                    Py_DECREF(result);
                    release_all(bufs, nb);
                    return NULL;
                }
                total_sq = 0.0;
                for (i = 0; i < supported_count; i++) {
                    PyList_SET_ITEM(all_list, i,
                                    PyLong_FromLong(all_sorted[i]));
                }
                for (i = 0; i < used; i++) {
                    total_sq += marker_sq[all_sorted[i]];
                    PyList_SET_ITEM(supported_list, i,
                                    PyLong_FromLong(all_sorted[i]));
                }
                error = sqrt(total_sq / (8.0 * (double)used));
            }
        }
        if (usable && prev != NULL) {
            double q[4];
            double mag = sqrt(rvec[0] * rvec[0] + rvec[1] * rvec[1] +
                              rvec[2] * rvec[2]);
            if (mag < 1e-12) {
                q[0] = q[1] = q[2] = 0.0;
                q[3] = 1.0;
            } else {
                double half = 0.5 * mag;
                double scale = sin(half) / mag;
                q[0] = rvec[0] * scale;
                q[1] = rvec[1] * scale;
                q[2] = rvec[2] * scale;
                q[3] = cos(half);
            }
            {
                double dot = fabs(prev[0] * q[0] + prev[1] * q[1] +
                                  prev[2] * q[2] + prev[3] * q[3]);
                dot = clamp_double(dot, 0.0, 1.0);
                angle = 2.0 * acos(dot) * (180.0 / PI);
            }
        }
        entry = Py_BuildValue("(ndOOd)", cand, error, supported_list,
                              all_list, angle);
        /* Py_BuildValue with O does not steal refs; decrement ours. */
        Py_DECREF(supported_list);
        Py_DECREF(all_list);
        if (!entry) {
            Py_DECREF(result);
            release_all(bufs, nb);
            return NULL;
        }
        if (PyList_Append(result, entry) != 0) {
            Py_DECREF(entry);
            Py_DECREF(result);
            release_all(bufs, nb);
            return NULL;
        }
        Py_DECREF(entry);
    }
    release_all(bufs, nb);
    return result;
}

static PyObject *
py_board_pose_transform(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *board_quat, *object_inverse, *object_offset;
    double *optical_pos, *optical_rot, *camera_pos, *q_camera;
    double *out_pos, *out_rot;
    double q_view_board[4], q_view_object[4], quat_tmp[4];
    double rotated[3], view_pos[3];
    (void)self;

    if (nargs != 9) {
        PyErr_SetString(PyExc_TypeError,
                        "board_pose_transform expects 9 arguments");
        return NULL;
    }
    board_quat = take_buf(bufs, &nb, args[0], 4, 0);
    object_inverse = take_buf(bufs, &nb, args[1], 4, 0);
    object_offset = take_buf(bufs, &nb, args[2], 3, 0);
    optical_pos = take_buf(bufs, &nb, args[3], 3, 0);
    optical_rot = take_buf(bufs, &nb, args[4], 4, 0);
    camera_pos = take_buf(bufs, &nb, args[5], 3, 0);
    q_camera = take_buf(bufs, &nb, args[6], 4, 0);
    if (!board_quat || !object_inverse || !object_offset ||
        !optical_pos || !optical_rot || !camera_pos || !q_camera) {
        return unsupported(bufs, nb);
    }
    out_pos = take_buf(bufs, &nb, args[7], 3, 1);
    out_rot = take_buf(bufs, &nb, args[8], 4, 1);
    if (!out_pos || !out_rot) {
        return unsupported(bufs, nb);
    }

    quat_multiply(q_camera, optical_rot, quat_tmp);
    normalize_quat_inplace(quat_tmp, q_view_board);
    quat_rotate(q_camera, optical_pos, rotated);
    view_pos[0] = camera_pos[0] + rotated[0];
    view_pos[1] = camera_pos[1] + rotated[1];
    view_pos[2] = camera_pos[2] + rotated[2];

    quat_multiply(q_view_board, object_inverse, quat_tmp);
    normalize_quat_inplace(quat_tmp, q_view_object);
    quat_rotate(q_view_object, object_offset, rotated);
    out_pos[0] = view_pos[0] - rotated[0];
    out_pos[1] = view_pos[1] - rotated[1];
    out_pos[2] = view_pos[2] - rotated[2];
    memcpy(out_rot, q_view_object, 4 * sizeof(double));
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

static PyObject *
py_board_optical_rotation(PyObject *self, PyObject *const *args,
                          Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *board_quat, *object_rot, *q_camera, *out_rot;
    double q_view_board[4], quat_tmp[4], conjugate_q[4];
    (void)self;

    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError,
                        "board_optical_rotation expects 4 arguments");
        return NULL;
    }
    board_quat = take_buf(bufs, &nb, args[0], 4, 0);
    object_rot = take_buf(bufs, &nb, args[1], 4, 0);
    q_camera = take_buf(bufs, &nb, args[2], 4, 0);
    if (!board_quat || !object_rot || !q_camera) {
        return unsupported(bufs, nb);
    }
    out_rot = take_buf(bufs, &nb, args[3], 4, 1);
    if (!out_rot) {
        return unsupported(bufs, nb);
    }
    quat_multiply(object_rot, board_quat, quat_tmp);
    normalize_quat_inplace(quat_tmp, q_view_board);
    conjugate_q[0] = -q_camera[0];
    conjugate_q[1] = -q_camera[1];
    conjugate_q[2] = -q_camera[2];
    conjugate_q[3] = q_camera[3];
    quat_multiply(conjugate_q, q_view_board, quat_tmp);
    normalize_quat_inplace(quat_tmp, out_rot);
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

static PyObject *
py_measurement_covariance(PyObject *self, PyObject *const *args,
                          Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double distance, image_sigma, incidence, fx, fy, width_m, base_sigma;
    double *rotation, *out_pos, *out_ori;
    long marker_count;
    double z, f, sigma_px, count, corner_count, incidence_cos;
    double lateral, depth, angular, lateral_sq, depth_sq, angular_sq;
    int i, j;
    (void)self;

    if (nargs != 11) {
        PyErr_SetString(PyExc_TypeError,
                        "measurement_covariance expects 11 arguments");
        return NULL;
    }
    distance = PyFloat_AsDouble(args[0]);
    image_sigma = PyFloat_AsDouble(args[1]);
    marker_count = PyLong_AsLong(args[2]);
    incidence = PyFloat_AsDouble(args[3]);
    fx = PyFloat_AsDouble(args[4]);
    fy = PyFloat_AsDouble(args[5]);
    width_m = PyFloat_AsDouble(args[6]);
    base_sigma = PyFloat_AsDouble(args[8]);
    if (PyErr_Occurred() || !isfinite(distance) || !isfinite(image_sigma) ||
        !isfinite(incidence) || !isfinite(fx) || !isfinite(fy) ||
        !isfinite(width_m) || !isfinite(base_sigma)) {
        PyErr_Clear();
        Py_RETURN_NOTIMPLEMENTED;
    }
    rotation = take_buf(bufs, &nb, args[7], 9, 0);
    out_pos = take_buf(bufs, &nb, args[9], 9, 1);
    out_ori = take_buf(bufs, &nb, args[10], 9, 1);
    if (!rotation || !out_pos || !out_ori) {
        return unsupported(bufs, nb);
    }

    z = distance > 0.05 ? distance : 0.05;
    f = 0.5 * (fx + fy);
    if (f < 1.0) {
        f = 1.0;
    }
    sigma_px = image_sigma > base_sigma ? image_sigma : base_sigma;
    if (marker_count < 1) {
        marker_count = 1;
    }
    count = (double)marker_count;
    corner_count = 4.0 * count;
    if (corner_count < 4.0) {
        corner_count = 4.0;
    }
    if (incidence > 1.35) {
        incidence = 1.35;
    }
    incidence_cos = cos(incidence);
    if (incidence_cos < 0.25) {
        incidence_cos = 0.25;
    }
    lateral = z * sigma_px /
              (f * sqrt(corner_count)) / incidence_cos;
    depth = z * z * sigma_px /
            (f * (width_m > 0.05 ? width_m : 0.05) * sqrt(count)) /
            incidence_cos;
    if (lateral < 0.003) {
        lateral = 0.003;
    }
    if (depth < 0.008) {
        depth = 0.008;
    }
    angular = sigma_px / (f * sqrt(corner_count)) / incidence_cos;
    if (angular < 0.029670597283903602) { /* radians(1.7) */
        angular = 0.029670597283903602;
    }
    if (marker_count == 1) {
        lateral *= 1.5;
        depth *= 2.0;
        angular *= 2.0;
    }
    lateral_sq = lateral * lateral;
    depth_sq = depth * depth;
    for (i = 0; i < 3; i++) {
        for (j = i; j < 3; j++) {
            double value =
                rotation[i * 3 + 0] * lateral_sq * rotation[j * 3 + 0] +
                rotation[i * 3 + 1] * lateral_sq * rotation[j * 3 + 1] +
                rotation[i * 3 + 2] * depth_sq * rotation[j * 3 + 2];
            out_pos[i * 3 + j] = value;
            out_pos[j * 3 + i] = value;
        }
    }
    angular_sq = angular * angular;
    for (i = 0; i < 9; i++) {
        out_ori[i] = 0.0;
    }
    out_ori[0] = angular_sq;
    out_ori[4] = angular_sq;
    out_ori[8] = angular_sq;
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

typedef struct {
    double x;
    double y;
} HullPoint;

static int
hull_point_cmp(const void *left, const void *right)
{
    const HullPoint *a = (const HullPoint *)left;
    const HullPoint *b = (const HullPoint *)right;
    if (a->x < b->x) {
        return -1;
    }
    if (a->x > b->x) {
        return 1;
    }
    if (a->y < b->y) {
        return -1;
    }
    if (a->y > b->y) {
        return 1;
    }
    return 0;
}

static double
hull_cross(const HullPoint *o, const HullPoint *a, const HullPoint *b)
{
    return (a->x - o->x) * (b->y - o->y) -
           (a->y - o->y) * (b->x - o->x);
}

static PyObject *
py_points_summary(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    Buf bufs[MAX_BUFS];
    int nb = 0;
    double *points, *out;
    Py_ssize_t npoints, i, k, hull_count;
    double min_x, max_x, min_y, max_y, span, area = 0.0;
    HullPoint *sorted = NULL;
    HullPoint *hull = NULL;
    (void)self;

    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError,
                        "points_summary expects 2 arguments");
        return NULL;
    }
    if (!PyObject_CheckBuffer(args[0])) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    {
        Buf probe;
        if (!buf_get(&probe, args[0], 0)) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        if (probe.view.ndim != 2 || probe.view.shape == NULL ||
            probe.view.shape[1] != 2 ||
            probe.view.len % (2 * (Py_ssize_t)sizeof(double)) != 0) {
            PyBuffer_Release(&probe.view);
            Py_RETURN_NOTIMPLEMENTED;
        }
        npoints = probe.view.len / (2 * (Py_ssize_t)sizeof(double));
        PyBuffer_Release(&probe.view);
    }
    points = take_buf(bufs, &nb, args[0], (size_t)npoints * 2, 0);
    out = take_buf(bufs, &nb, args[1], 2, 1);
    if (!points || !out) {
        return unsupported(bufs, nb);
    }
    if (npoints == 0) {
        out[0] = 0.0;
        out[1] = 0.0;
        release_all(bufs, nb);
        Py_RETURN_TRUE;
    }
    min_x = max_x = points[0];
    min_y = max_y = points[1];
    for (i = 1; i < npoints; i++) {
        double x = points[i * 2];
        double y = points[i * 2 + 1];
        if (!isfinite(x) || !isfinite(y)) {
            release_all(bufs, nb);
            Py_RETURN_NOTIMPLEMENTED;
        }
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }
    span = hypot(max_x - min_x, max_y - min_y);
    if (npoints >= 3) {
        /* Match the previous OpenCV path: the hull operated on float32
         * projected points, then contourArea measured the resulting polygon. */
        sorted = (HullPoint *)malloc((size_t)npoints * sizeof(HullPoint));
        hull = (HullPoint *)malloc((size_t)(2 * npoints) * sizeof(HullPoint));
        if (!sorted || !hull) {
            free(sorted);
            free(hull);
            release_all(bufs, nb);
            return PyErr_NoMemory();
        }
        for (i = 0; i < npoints; i++) {
            sorted[i].x = (double)(float)points[i * 2];
            sorted[i].y = (double)(float)points[i * 2 + 1];
        }
        qsort(sorted, (size_t)npoints, sizeof(HullPoint), hull_point_cmp);
        /* Andrew monotone chain; remove collinear points like convexHull. */
        hull_count = 0;
        for (i = 0; i < npoints; i++) {
            while (hull_count >= 2 &&
                   hull_cross(&hull[hull_count - 2], &hull[hull_count - 1],
                              &sorted[i]) <= 0.0) {
                hull_count--;
            }
            hull[hull_count++] = sorted[i];
        }
        {
            Py_ssize_t lower_count = hull_count + 1;
            for (i = npoints - 2; i >= 0; i--) {
                while (hull_count >= lower_count &&
                       hull_cross(&hull[hull_count - 2], &hull[hull_count - 1],
                                  &sorted[i]) <= 0.0) {
                    hull_count--;
                }
                hull[hull_count++] = sorted[i];
            }
            if (hull_count > 1) {
                hull_count--;
            }
        }
        if (hull_count >= 3) {
            double twice_area = 0.0;
            for (k = 0; k < hull_count; k++) {
                const HullPoint *a = &hull[k];
                const HullPoint *b = &hull[(k + 1) % hull_count];
                twice_area += a->x * b->y - b->x * a->y;
            }
            area = fabs(twice_area) * 0.5;
        }
        free(sorted);
        free(hull);
    }
    out[0] = span;
    out[1] = area;
    release_all(bufs, nb);
    Py_RETURN_TRUE;
}

static PyMethodDef native_methods[] = {
    {"ekf_propagate", FASTCALL_METHOD(py_ekf_propagate), METH_FASTCALL,
     "Propagate one EKF state into fresh output arrays."},
    {"ekf_update", FASTCALL_METHOD(py_ekf_update), METH_FASTCALL,
     "Apply one EKF measurement update in place."},
    {"ekf_sigmas", py_ekf_sigmas, METH_O,
     "Return (position_sigma, orientation_sigma) from a 12x12 covariance."},
    {"safe_sigma3", py_safe_sigma3, METH_O,
     "Largest axis standard deviation of a contiguous 3x3 covariance."},
    {"project_points", FASTCALL_METHOD(py_project_points), METH_FASTCALL,
     "Project board points with the OpenCV plumb/rational model."},
    {"rms_difference", FASTCALL_METHOD(py_rms_difference), METH_FASTCALL,
     "RMS difference of two float64 arrays."},
    {"diagnostics_from_projection",
     FASTCALL_METHOD(py_diagnostics_from_projection), METH_FASTCALL,
     "Per-marker and total reprojection errors."},
    {"evaluate_candidates", FASTCALL_METHOD(py_evaluate_candidates),
     METH_FASTCALL,
     "Project and score initial PnP candidates in one call."},
    {"board_pose_transform", FASTCALL_METHOD(py_board_pose_transform),
     METH_FASTCALL,
     "Convert an optical board pose into the object/view frame."},
    {"board_optical_rotation", FASTCALL_METHOD(py_board_optical_rotation),
     METH_FASTCALL,
     "Convert an object rotation into the optical board frame."},
    {"measurement_covariance", FASTCALL_METHOD(py_measurement_covariance),
     METH_FASTCALL,
     "Build position and orientation covariance matrices for a board."},
    {"points_summary", FASTCALL_METHOD(py_points_summary),
     METH_FASTCALL,
     "Return (diagonal span, convex hull area) for 2-D points."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef native_module = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Native hot-path math for OpenVR Cardboard.",
    -1,
    native_methods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC
PyInit__native(void)
{
    PyObject *module;
    if (PyType_Ready(&EkfEngineType) < 0) {
        return NULL;
    }
    module = PyModule_Create(&native_module);
    if (module == NULL) {
        return NULL;
    }
    Py_INCREF(&EkfEngineType);
    if (PyModule_AddObject(
            module, "EkfEngine", (PyObject *)&EkfEngineType) < 0) {
        Py_DECREF(&EkfEngineType);
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
