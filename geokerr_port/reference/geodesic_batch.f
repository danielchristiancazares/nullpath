      PROGRAM GEODESIC_BATCH
C     Asks the original GeoKerr (geokerr_original.f, Dexter & Agol 2009) where photons came from. NullPath's
C     tests/test_geokerr.cu compares itself with the answers.
C
C     geodesic_inputs.dat holds the number of photons, then one per line, in units of M and with energy 1 at infinity:
C       a, r, theta, lambda, p_theta, s
C     A camera at (r, theta, phi = 0) catches the photon. lambda is its p_phi, and s the sign of its p_r: 1 if it is
C     moving away from the hole, -1 if it is moving in.
C
C     geodesic_outputs.dat repeats each line and adds
C       fate, mu, phi
C     fate is 1 if the photon came from the sky and 0 if it came from the hole. mu = cos(theta) and phi are the point of
C     the sky, with whole turns counted in phi (both are 0 for a photon from the hole).
      IMPLICIT NONE
      INTEGER N, I, S, FATE, TPM, TPR, NCASE
      DOUBLE PRECISION A, R, THETA, L, PTHETA, L2, Q2, U0, UF, MU0, MUF, SU, SM, PHI, UPLUS
      DOUBLE PRECISION IU, H1, U1, U2, U3, U4, RFFU0, RFFU1, RFFMU1, RFFMU2, RFFMU3, IU0, I1MU, I3MU
      DOUBLE PRECISION PHIMU, TMU, PHIU, TU, LAMBDA, RDC, RJC, TU01, TU02, TU03, TU04, TMU1, TMU3, PHIMU1, PHIMU3

      OPEN(UNIT=10, FILE='geodesic_inputs.dat', STATUS='OLD')
      OPEN(UNIT=20, FILE='geodesic_outputs.dat', STATUS='UNKNOWN')
      READ(10,*) N
      WRITE(20,'(I0)') N

      DO I = 1, N
        READ(10,*) A, R, THETA, L, PTHETA, S
        L2 = L*L
        U0 = 1.D0/R
        UF = 0.D0
        MU0 = COS(THETA)
        IF (ABS(MU0) .LT. 1.D-15) MU0 = 0.D0
        Q2 = PTHETA**2 + MU0**2*(L2/SIN(THETA)**2 - A*A)

C       GeoKerr follows a photon forward. Turning p_r and p_theta around makes that the past of this photon, except that
C       phi then changes by the opposite amount.
        SU = S
        SM = SIGN(1.D0, PTHETA)
        TPR = (S + 1)/2
        CALL GEOMU(U0,UF,MU0,MUF,A,L,L2,Q2,IU,TPM,TPR,SU,SM,NCASE,H1,
     &             U1,U2,U3,U4,RFFU0,RFFU1,RFFMU1,RFFMU2,RFFMU3,IU0,I1MU,I3MU,.TRUE.,.TRUE.)

C       In cases 1 and 7 the way in ends at u = u2, unless that is inside the horizon. In cases 2 and 8 the way out ends
C       at u3. Otherwise nothing stops the photon.
        UPLUS = 1.D0/(1.D0 + SQRT(1.D0 - A*A))
        FATE = 0
        IF (S .GT. 0 .AND. (NCASE .EQ. 1 .OR. NCASE .EQ. 7)) THEN
          IF (U2 .LT. UPLUS) FATE = 1
        ELSE IF (S .LT. 0 .AND. NCASE .NE. 2 .AND. NCASE .NE. 8) THEN
          FATE = 1
        ENDIF

        PHI = 0.D0
        IF (FATE .EQ. 1) THEN
          CALL GEOPHITIME(U0,UF,MU0,MUF,A,L,L2,Q2,TPM,TPR,SU,SM,IU,H1,
     &         PHIMU,TMU,NCASE,U1,U2,U3,U4,PHIU,TU,LAMBDA,RFFU0,RFFU1,RFFMU1,RFFMU2,RFFMU3,
     &         RDC,RJC,TU01,TU02,TU03,TU04,TMU1,TMU3,PHIMU1,PHIMU3,.TRUE.)
          PHI = -(PHIMU + PHIU)
          IF (MUF .NE. MUF .OR. PHI .NE. PHI) THEN
            WRITE(6,*) 'GeoKerr has no number for photon', I
            STOP 1
          ENDIF
        ELSE
          MUF = 0.D0
        ENDIF
        WRITE(20,'(5(1X,ES23.16),2(1X,I2),2(1X,ES23.16))') A, R, THETA, L, PTHETA, S, FATE, MUF, PHI
      END DO
      WRITE(6,*) 'Wrote', N, 'photons to geodesic_outputs.dat'
      END
