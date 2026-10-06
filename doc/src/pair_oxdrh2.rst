.. index:: pair_style oxdrh2/excv
.. index:: pair_style oxdrh2/hbond
.. index:: pair_style oxdrh2/xstk
.. index:: pair_style oxdrh2/coaxstk
.. index:: pair_style oxdrh2/dh

pair_style oxdrh2/excv command
==============================

pair_style oxdrh2/hbond command
===============================

pair_style oxdrh2/xstk command
==============================

pair_style oxdrh2/coaxstk command
=================================

pair_style oxdrh2/dh command
============================

Syntax
""""""

.. code-block:: LAMMPS

   pair_style style1

   pair_coeff * * style2 args [keyword value]

* style1 = *hybrid/overlay oxdna2/excv oxrna2/excv oxdrh2/excv oxdna2/stk oxrna2/stk oxdna2/hbond oxrna2/hbond oxdrh2/hbond oxdna2/xstk oxrna2/xstk oxdrh2/xstk oxdna2/coaxstk oxrna2/coaxstk oxdrh2/coaxstk oxdna2/dh oxrna2/dh oxdrh2/dh*
* style2 = *oxdrh2/excv* or *oxdrh2/hbond* or *oxdrh2/xstk* or *oxdrh2/coaxstk* or *oxdrh2/dh*
* args = list of arguments for these particular styles
* zero or one keyword/value pair may be appended to *oxdna2/dh*
* keyword = *half_charged_ends*

.. parsed-literal::

     *oxdrh2/hbond* args = seq eps 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
       seq = seqav (for average sequence base-pairing strength) or seqdep (for sequence-dependent base-pairing strength)
       eps = 1.5 (LJ units) or XXX (real units), average hydrogen bonding strength between A-T and C-G Watson-Crick base pairs, 0 between all other pairs
     *oxdna2/dh* args [keyword value] = T rhos qeff [half_charged_ends no|yes]
       T = temperature (LJ units: 0.1 = 300 K, real units: 300 = 300 K)
       rhos = salt concentration (mole per litre)
       qeff = 1.02455 (effective charge in elementary charges)
       half_charged_ends yes = set half charge at terminal nucleotides
       half_charged_ends no  = set full charge at terminal nucleotides

Examples
""""""""

.. code-block:: LAMMPS

   # LJ units
    pair_style hybrid/overlay oxdna2/excv oxrna2/excv oxdrh2/excv oxdna2/stk oxrna2/stk oxdna2/hbond oxrna2/hbond oxdrh2/hbond oxdna2/xstk oxrna2/xstk oxdrh2/xstk oxdna2/coaxstk oxrna2/coaxstk oxdrh2/coaxstk oxdna2/dh oxrna2/dh oxdrh2/dh
    pair_coeff 1*4 1*4 oxdna2/excv 2.0 0.7 0.675 2.0 0.515 0.5 2.0 0.33 0.32
    pair_coeff 5*8 5*8 oxrna2/excv 2.0 0.7 0.675 2.0 0.515 0.5 2.0 0.33 0.32
    pair_coeff 1*4 5*8 oxdrh2/excv 2.0 0.7 0.675 2.0 0.515 0.5 2.0 0.33 0.32
    pair_coeff 1*4 1*4 oxdna2/stk seqdep ${T} 1.3523 2.6717 6.0 0.4 0.9 0.32 0.75 1.3 0 0.8 0.9 0 0.95 0.9 0 0.95 2.0 0.65 2.0 0.65
    pair_coeff 5*8 5*8 oxrna2/stk seqdep ${T} 1.40206 2.77 6.0 0.43 0.93 0.35 0.78 0.9 0 0.95 0.9 0 0.95 1.3 0 0.8 1.3 0 0.8 2.0 0.65 2.0 0.65
    pair_coeff 1 4 oxdna2/hbond   seqdep 1.0678 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 2 3 oxdna2/hbond   seqdep 1.0678 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 5 8 oxrna2/hbond   seqdep 0.870439 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 6 7 oxrna2/hbond   seqdep 0.870439 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 7 8 oxrna2/hbond   seqdep 0.870439 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 1 8 oxdrh2/hbond   seqdep 1.5 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 2 7 oxdrh2/hbond   seqdep 1.5 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 3 6 oxdrh2/hbond   seqdep 1.5 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 4 5 oxdrh2/hbond   seqdep 1.5 8.0 0.4 0.75 0.34 0.7 1.5 0 0.7 1.5 0 0.7 1.5 0 0.7 0.46 3.141592653589793 0.7 4.0 1.5707963267948966 0.45 4.0 1.5707963267948966 0.45
    pair_coeff 1*4 1*4 oxdna2/xstk 47.5 0.575 0.675 0.495 0.655 2.25 0.791592653589793 0.58 1.7 1.0 0.68 1.7 1.0 0.68 1.5 0 0.65 1.7 0.875 0.68 1.7 0.875 0.68
    pair_coeff 5*8 5*8 oxrna2/xstk 59.9626 0.5 0.6 0.42 0.58 2.25 0.505 0.58 1.7 1.266 0.68 1.7 1.266 0.68 1.7 0.309 0.68 1.7 0.309 0.68
    pair_coeff 1*4 5*8 oxdrh2/xstk 44.535 0.575 0.675 0.495 0.655 2.25 0.791592653589793 0.58 1.7 1.0 0.68 1.7 1.0 0.68 1.5 0 0.65 1.7 0.875 0.68 1.7 0.875 0.68
    pair_coeff 1*4 1*4 oxdna2/coaxstk 58.5 0.4 0.6 0.22 0.58 2.0 2.891592653589793 0.65 1.3 0 0.8 0.9 0 0.95 0.9 0 0.95 40.0 3.116592653589793
    pair_coeff 5*8 5*8 oxrna2/coaxstk 80 0.5 0.6 0.42 0.58 2.0 2.592 0.65 1.3 0.151 0.8 0.9 0.685 0.95 0.9 0.685 0.95 2.0 -0.65 2.0 -0.65
    pair_coeff 1*4 5*8 oxdrh2/coaxstk 58.5 0.4 0.6 0.22 0.58 2.0 2.541592653589793 0.65 1.3 0 0.8 0.9 0 0.95 0.9 0 0.95 2.0 -0.65 2.0 -0.65
    pair_coeff 1*4 1*4 oxdna2/dh  0.1 0.2 0.815
    pair_coeff 5*8 5*8 oxrna2/dh  0.1 0.2 1.02455
    pair_coeff 1*4 5*8 oxdrh2/dh  0.1 0.2 1.02455

.. note::

   The coefficients in the above examples are provided in forms
   compatible with both *units lj* and *units real* (see documentation
   of :doc:`units <units>`).

Description
"""""""""""
.. versionadded:: 30Sep2026

The *oxdrh2* pair styles compute the pairwise-additive parts of the
oxDRH force field for coarse-grained modelling of DNA:RNA hybrids :ref:`(Ratajczyk) <Ratajczyk>`.
The effective interaction between the nucleotides consists of potentials for the
DNA-DNA and RNA-RNA interactions as well as excluded volume interaction *oxdrh2/excv*,
cross-stacking *oxdna2/xstk*, coaxial stacking interaction
*oxdrh2/coaxstk* and electrostatic Debye-Hueckel interaction *oxdrh2/dh*, 
and the hydrogen-bonding interaction *oxdrh2/hbond* between
complementary pairs of nucleotides on opposite strands. Average sequence
or sequence-dependent stacking and base-pairing strengths are supported
:ref:`(Sulc1) <Sulc41>`.

The exact functional form of the pair styles is rather complex. The
individual potentials consist of products of modulation factors, which
themselves are constructed from a number of more basic potentials
(Morse, Lennard-Jones, harmonic angle and distance) as well as quadratic
smoothing and modulation terms.  We refer to :ref:`(Snodin) <Snodin3>`
for oxDNA2, :ref:`(Sulc2) <Sulc42>` for oxRNA2, and the original oxDNA 
publications :ref:`(Ouldridge-DPhil) <Ouldridge-DPhil5>` and 
:ref:`(Ouldridge) <Ouldridge5>`.

.. note::

   These pair styles have to be used together with the related oxDNA2
   bond style *oxdna2/fene* for the connectivity of the phosphate
   backbone (see also documentation of :doc:`bond_style oxdna2/fene
   <bond_oxdna>`). Most of the coefficients in the above example have to
   be kept fixed and cannot be changed without reparameterizing the
   entire model.  Exceptions are the first two coefficients after
   *oxdna2/stk* (seq=seqdep and T=0.1 and
   corresponding *real unit* equivalents in the above examples), the
   first coefficient after *oxdna2/hbond* (seq=seqdep in the above
   example) and the two coefficients after *oxdna2/dh* (T=0.1 and
   rhos=0.5 in the above example).
   *oxdna2/dh* has the option to set half a charge at terminal nucleotides
   (half_charged_ends yes) to aid coaxial stacking. When using a
   Langevin thermostat e.g. through :doc:`fix langevin <fix_langevin>` or
   :doc:`fix nve/dotc/langevin <fix_nve_dotc_langevin>` the temperature
   coefficients have to be matched to the one used in the fix.

.. note::

   These pair styles have to be used with the *atom_style hybrid bond
   ellipsoid oxdna* (see documentation of :doc:`atom_style
   <atom_style>`). The *atom_style oxdna* stores the 3'-to-5' polarity
   of the nucleotide strand, which is set through the bond topology in
   the data file. The first (second) atom in a bond definition is
   understood to point towards the 3'-end (5'-end) of the strand.

.. warning::

   If data files are produced with :doc:`write_data <write_data>`, then
   the :doc:`newton <newton>` command should be set to *newton on*.
   Otherwise the data files will not have the same 3'-to-5' polarity
   as the initial data file. This limitation does not apply to
   binary restart files produced with :doc:`write_restart <write_restart>`.

Example input and data files for DNA duplexes can be found in
``examples/PACKAGES/cgdna/examples``.  A simple python setup tool which
creates single straight or helical DNA strands, DNA duplexes or arrays
of DNA duplexes can be found in ``examples/PACKAGES/cgdna/util/``.

Please cite :ref:`(Henrich) <Henrich7>` in any publication that uses
this implementation. An updated documentation that contains general
information on the model, its implementation and performance as well as
the structure of the data and input file can be found `here
<PDF/CG-DNA.pdf>`_.

Please cite also the relevant oxNA publication, which introduces 
the DNA:RNA hybrid model :ref:`(Ratajczyk) <Ratajczyk>`.

----------

Unique base pairing
""""""""""""""""""""""

Unique base pairing describes the restriction on the specific complementary
nucleotide with which a particular base can pair. This can be used to prevent
asymmetric base pairs or to simplify the free energy landscape. With unique
base pairing enabled base pairs can only form between complementary nucleotides
with specific atom IDs. This functionality draws on :doc:`fix property/atom <fix_property_atom>`
and a modified :doc:`read_data <read_data>` command.

To use unique base pairing, the data file of a system with N nucleotides must contain a section like

.. code-block:: LAMMPS

   Basepairs # i_idc

   1 idc1
   2 idc2
   3 idc3
   4 idc4
   ...
   N idcN

where idc is the non-negative atom ID of a complementary nucleotide that binds uniquely
to the preceding atom ID.

Unique base pairing can be combined with normal base pairing by setting a zero or negative value for idc.
For instance, in a 4-mer with 8 nucleotides consisting of a ssDNA strand 3'-A-A-A-A-5' with atom IDs 3'-1-2-3-4-5'
and a complementary strand 5'-T-T-T-T-3' with atom IDs 5'-8-7-6-5-3' set up as

.. code-block:: LAMMPS

   Basepairs # i_idc

   1 8
   2 -1
   3 -1
   4 5
   5 4
   6 -1
   7 -1
   8 1

the A nucleotide with ID 1 can only hybridize with the T nucleotide with ID 8 and
the A nucleotide with ID 4 can only hybridize with the T nucleotide with ID 5,
whereas the A nucleotides with ID 2 and 3 can hybridize with either T nucleotide with ID 6 and 7.

The input file requires an instance of the :doc:`fix property/atom <fix_property_atom>` and a
:doc:`read_data <read_data>` command as follows:

.. code-block:: LAMMPS

   fix Basepairs all property/atom i_idc ghost yes
   read_data file fix Basepairs NULL Basepairs

where *file* is the name of the data file and the only modifiable argument.
An example input and data file for a dsDNA ring can be found in
``examples/PACKAGES/cgdna/examples/lj_units/oxDNA3/unique_bp``
and in
``examples/PACKAGES/cgdna/examples/real_units/oxDNA3/unique_bp``.

----------

Restrictions
""""""""""""

These pair styles can only be used if LAMMPS was built with the
CG-DNA package and the MOLECULE and ASPHERE package.  See the
:doc:`Build package <Build_package>` page for more info.

Related commands
""""""""""""""""

:doc:`bond_style oxdna2/fene <bond_oxdna>`, :doc:`pair_coeff <pair_coeff>`,
:doc:`bond_style oxdna/fene <bond_oxdna>`, :doc:`pair_style oxdna/excv <pair_oxdna>`,
:doc:`bond_style oxrna2/fene <bond_oxdna>`, :doc:`pair_style oxrna2/excv <pair_oxrna2>`,
:doc:`atom_style oxdna <atom_style>`, :doc:`fix nve/dotc/langevin <fix_nve_dotc_langevin>`

Default
"""""""

Default of *half_charged_ends* is *no*.

----------

.. _Henrich7:

**(Henrich)** O. Henrich, Y. A. Gutierrez-Fosado, T. Curk, T. E. Ouldridge, Eur. Phys. J. E 41, 57 (2018).

.. _Ratajczyk:

**(Ratajczyk)** E. Ratajczyk, P. Sulc, A.J. Turberfield, J.P.K. Doye, A.A. Louis, J. Chem. Phys. 160, 115101 (2024).

.. _Snodin3:

**(Snodin)** B.E. Snodin, F. Randisi, M. Mosayebi, et al., J. Chem. Phys. 142, 234901 (2015).

.. _Sulc41:

**(Sulc1)** P. Sulc, F. Romano, T.E. Ouldridge, L. Rovigatti, J.P.K. Doye, A.A. Louis, J. Chem. Phys. 137, 135101 (2012).

.. _Sulc42:

**(Sulc2)** P. Sulc, F. Romano, T. E. Ouldridge, et al., J. Chem. Phys. 140, 235102 (2014).

.. _Ouldridge-DPhil5:

**(Ouldridge-DPhil)** T.E. Ouldridge, Coarse-grained modelling of DNA and DNA self-assembly, DPhil. University of Oxford (2011).

.. _Ouldridge5:

**(Ouldridge)** T.E. Ouldridge, A.A. Louis, J.P.K. Doye, J. Chem. Phys. 134, 085101 (2011).

