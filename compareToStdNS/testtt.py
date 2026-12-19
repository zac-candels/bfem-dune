import dune.fem, dune.grid, dune.alugrid
domain = dune.grid.cartesianDomain([0, 0], [1, 1], [4, 4])
mesh = dune.fem.view.adaptiveLeafGridView(dune.alugrid.aluConformGrid(domain))
V = dune.fem.space.lagrange(mesh, order=1, storage="petsc")
u = V.interpolate(1.0, name="u")
print(type(u.as_petsc), u.as_petsc.getSize())